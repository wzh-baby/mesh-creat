#!/usr/bin/env python3
"""Compile and validate a generic screw/thread interface.

This stage sits after the whole-object SAM3D reconstruction and before the
physics handoff.  It does not estimate mass or contact parameters.  It uses
the part meshes as the geometric source of truth, derives the mating envelope
from the declared relation or paired feature hypotheses, and emits the same
male/female helical fragments for every threaded object.  A missing neck span
is represented by an explicit neck-extension fragment instead of silently
letting a cap float through a body.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import trimesh

from geometry_feature_compiler import compile_features


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _finite(value, name, positive=False, nonnegative=False):
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    value = float(value)
    if positive and value <= 0:
        raise ValueError(f"{name} must be > 0")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


def _vec(value, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all() or np.linalg.norm(value) < 1e-9:
        raise ValueError(f"{name} must be a non-zero finite 3-vector")
    return value / np.linalg.norm(value)


def _mesh(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError(f"mesh has no faces: {path}")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError(f"mesh contains non-finite vertices: {path}")
    return mesh


def _frame(axis):
    helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(helper, axis)
    x /= np.linalg.norm(x)
    y = np.cross(axis, x)
    return np.column_stack((x, y, axis))


def _cylinder_axis(radius, height, center, axis):
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=64)
    transform = np.eye(4)
    transform[:3, :3] = _frame(axis)
    transform[:3, 3] = center
    mesh.apply_transform(transform)
    return mesh


def _band_stats(mesh, origin, axis, height):
    points = np.asarray(mesh.vertices, dtype=float) - origin
    axial = points @ axis
    radial = np.linalg.norm(points - np.outer(axial, axis), axis=1)
    band = np.abs(axial) <= max(height * 0.75, 0.002)
    if int(np.count_nonzero(band)) < 32:
        band = np.ones(len(points), dtype=bool)
    values = radial[band]
    return {
        "samples": int(len(values)),
        "radial_q05_m": float(np.quantile(values, 0.05)),
        "radial_q50_m": float(np.quantile(values, 0.50)),
        "radial_q95_m": float(np.quantile(values, 0.95)),
        "axial_min_m": float(np.min(axial)),
        "axial_max_m": float(np.max(axial)),
    }


def _feature_interface(feature_plan, name, parent, child):
    features = feature_plan.get("features", []) if isinstance(feature_plan, dict) else []
    matched = [
        item for item in features
        if isinstance(item, dict)
        and item.get("kind") in {"thread", "screw"}
        and item.get("pair_id") == name
        and {item.get("part"), item.get("mate_part", item.get("other_part"))} == {parent, child}
    ]
    if not matched:
        return None
    male = next((item for item in matched if item.get("mode", "male") == "male"), None)
    female = next((item for item in matched if item.get("mode") == "female"), None)
    if male is None or female is None:
        return None
    interface = {
        "axis": male.get("axis", [0, 1, 0]),
        "origin": male.get("origin", [0, 0, 0]),
        "pitch_m": male.get("pitch_m"),
        "turns": male.get("turns"),
        "male_radius_m": male.get("radius_m"),
        "female_radius_m": female.get("radius_m"),
        "ridge_height_m": male.get("ridge_height_m", female.get("ridge_height_m")),
        "clearance_m": male.get("clearance_m", female.get("clearance_m", 0.0001)),
        "evidence": list(dict.fromkeys((male.get("evidence") or []) + (female.get("evidence") or []))),
        "source": "paired_thread_features",
    }
    return interface


def _interfaces(plan, feature_plan):
    result = []
    for item in plan.get("thread_interfaces", []) or []:
        result.append(copy.deepcopy(item))
    for joint in plan.get("joints", []) or []:
        if joint.get("type", joint.get("relation")) not in {"screw", "thread"}:
            continue
        if any(item.get("name") == joint.get("name") for item in result):
            continue
        item = copy.deepcopy(joint)
        item["name"] = item.get("name")
        item["parent"] = item.get("parent")
        item["child"] = item.get("child")
        item["axis"] = item.get("axis", [0, 1, 0])
        if "origin" in item:
            item["origin"] = item["origin"]
        elif "xyz" in item and np.linalg.norm(np.asarray(item["xyz"], dtype=float)) > 1e-9:
            item["origin"] = item["xyz"]
        item.update(item.get("interface") or {})
        feature = _feature_interface(feature_plan, item["name"], item["parent"], item["child"])
        if feature:
            for key, value in feature.items():
                if key not in item or item[key] is None or (key == "origin" and np.linalg.norm(np.asarray(item[key], dtype=float)) < 1e-9):
                    item[key] = value
        result.append(item)
    return result


def _cap_derived_geometry(item, meshes):
    """Infer a mating envelope from a cap or pump shell.

    Whole-object reconstructions often contain the outside of a detachable
    cap while the inside thread and the bottle neck are hidden.  The cap
    barrel is still a useful geometric anchor.  When a plan opts into this
    adapter, use the observed parent neck when it is narrow and otherwise
    derive the female host radius from the cap barrel.  The same relation
    checks and extension compiler then handle both cases.
    """
    parent = item["parent"]
    child = item["child"]
    axis = _vec(item.get("axis", [0, 1, 0]), f"{item.get('name')}.axis")
    origin = np.asarray(item.get("origin", [0, 0, 0]), dtype=float)
    pitch = _finite(item.get("pitch_m"), "pitch_m", positive=True)
    turns = _finite(item.get("turns"), "turns", positive=True)
    clearance = _finite(item.get("clearance_m", 0.0005), "clearance_m", nonnegative=True)
    child_stats = _band_stats(meshes[child], origin, axis, pitch * turns)
    parent_stats = _band_stats(meshes[parent], origin, axis, pitch * turns)

    barrel_radius = child_stats["radial_q50_m"]
    if barrel_radius <= 0:
        raise ValueError(f"{item.get('name')}: cap barrel radius is not measurable")

    # A structured feature plan can supply measured or inferred radii.  The
    # adapter only fills missing values, so it does not overwrite evidence
    # from an existing bottle-neck reconstruction.
    female = item.get("female_radius_m")
    if female is None:
        wall_ratio = float(item.get("cap_wall_ratio", 0.33))
        if not 0.05 <= wall_ratio < 0.8:
            raise ValueError(f"{item.get('name')}: cap_wall_ratio must be in [0.05, 0.8)")
        female = barrel_radius * (1.0 - wall_ratio)

    ridge = item.get("ridge_height_m")
    if ridge is None:
        ridge = min(pitch * 0.05, float(female) * 0.02)

    male = item.get("male_radius_m")
    if male is None:
        parent_radius = parent_stats["radial_q50_m"]
        # A narrow parent band is an observed neck.  A broad band means the
        # source surface ends at the shoulder, so leave a root margin for the
        # reconstructed neck before placing the thread crest.
        if parent_radius < barrel_radius * 0.80:
            male = parent_radius
        else:
            root_margin = float(item.get("thread_root_margin_m", min(0.0025, float(female) * 0.20)))
            male = float(female) - float(ridge) - clearance - root_margin

    male = _finite(male, "male_radius_m", positive=True)
    female = _finite(female, "female_radius_m", positive=True)
    ridge = _finite(ridge, "ridge_height_m", positive=True)
    if male + ridge + clearance > female + 1e-9:
        raise ValueError(f"{item.get('name')}: cap-derived thread envelope has no clearance")
    item["male_radius_m"] = male
    item["female_radius_m"] = female
    item["ridge_height_m"] = ridge
    item["geometry_adapter"] = "cap_derived_neck"
    item["geometry_adapter_evidence"] = {
        "cap_barrel_radius_m": float(barrel_radius),
        "parent_band_radius_q50_m": float(parent_stats["radial_q50_m"]),
        "parent_band_radius_q95_m": float(parent_stats["radial_q95_m"]),
        "wall_ratio": float(item.get("cap_wall_ratio", 0.33)),
        "root_margin_m": float(max(0.0, female - male - ridge - clearance)),
    }
    return item


def _validate_interface(item, meshes, parts):
    name = item.get("name")
    parent, child = item.get("parent"), item.get("child")
    if parent not in meshes or child not in meshes:
        raise ValueError(f"{name}: both parent and child meshes are required")
    if item.get("geometry_adapter") == "cap_derived_neck":
        item = _cap_derived_geometry(item, meshes)
    axis = _vec(item.get("axis", [0, 1, 0]), f"{name}.axis")
    origin = np.asarray(item.get("origin", [0, 0, 0]), dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError(f"{name}.origin must be finite")
    pitch = _finite(item.get("pitch_m"), f"{name}.pitch_m", positive=True)
    turns = _finite(item.get("turns"), f"{name}.turns", positive=True)
    ridge = _finite(item.get("ridge_height_m", pitch * 0.22), f"{name}.ridge_height_m", positive=True)
    clearance = _finite(item.get("clearance_m", 0.0001), f"{name}.clearance_m", nonnegative=True)
    male = _finite(item.get("male_radius_m"), f"{name}.male_radius_m", positive=True)
    female = _finite(item.get("female_radius_m"), f"{name}.female_radius_m", positive=True)
    engagement = _finite(item.get("engagement_height_m", pitch * turns), f"{name}.engagement_height_m", positive=True)
    if engagement + 1e-9 < pitch * turns:
        raise ValueError(f"{name}: engagement_height_m is shorter than pitch*turns")
    crest = male + ridge
    if crest + clearance > female + 1e-9:
        raise ValueError(f"{name}: male crest plus clearance exceeds female inner radius")
    stats_parent = _band_stats(meshes[parent], origin, axis, engagement)
    stats_child = _band_stats(meshes[child], origin, axis, engagement)
    if crest > stats_parent["radial_q95_m"] + max(clearance, 1e-4):
        raise ValueError(f"{name}: male thread lies outside parent neck envelope")
    if female > stats_child["radial_q95_m"] + max(clearance, 1e-4):
        raise ValueError(f"{name}: female thread lies outside child cap envelope")
    if stats_child["radial_q05_m"] + 1e-9 < crest + clearance:
        raise ValueError(f"{name}: cap inner envelope leaves insufficient thread clearance")
    # The thread is allowed to be inferred when the whole mesh ends before the
    # declared engagement band.  The missing span is emitted as a neck proxy.
    axial_parent = np.asarray(meshes[parent].vertices) @ axis
    start = float(origin @ axis)
    end = start + engagement
    missing = max(0.0, end - float(axial_parent.max()))
    return {
        "name": name,
        "parent": parent,
        "child": child,
        "axis": axis.tolist(),
        "origin": origin.tolist(),
        "pitch_m": pitch,
        "turns": turns,
        "ridge_height_m": ridge,
        "clearance_m": clearance,
        "male_radius_m": male,
        "female_radius_m": female,
        "engagement_height_m": engagement,
        "crest_radius_m": crest,
        "parent_band": stats_parent,
        "child_band": stats_child,
        "parent_axial_missing_m": float(missing),
        "status": "passed",
        "geometry_adapter": item.get("geometry_adapter", "declared_interface"),
        "geometry_adapter_evidence": item.get("geometry_adapter_evidence"),
    }


def _feature_pair(item):
    common = {
        "kind": "thread",
        "pair_id": item["name"],
        "axis": item["axis"],
        "pitch_m": item["pitch_m"],
        "turns": item["turns"],
        "ridge_height_m": item["ridge_height_m"],
        "clearance_m": item["clearance_m"],
        "confidence": 1.0,
        "evidence": item.get("evidence") or ["whole-object mesh and threaded interface relation"],
        "source": "thread_interface_compiler",
    }
    male = {**common, "id": f"{item['name']}_male", "part": item["parent"], "mate_part": item["child"], "mode": "male", "origin": item["origin"], "radius_m": item["male_radius_m"]}
    female = {**common, "id": f"{item['name']}_female", "part": item["child"], "mate_part": item["parent"], "mode": "female", "origin": item["origin"], "radius_m": item["female_radius_m"]}
    return [male, female]


def _digest_mesh(mesh):
    h = hashlib.sha256()
    h.update(np.asarray(mesh.vertices, dtype=np.float64).tobytes())
    h.update(np.asarray(mesh.faces, dtype=np.int64).tobytes())
    return h.hexdigest()


def compile_thread_plan(structure_plan, output, feature_plan=None, source_hdf5=None, include_feature_geometry=True):
    structure_plan = Path(structure_plan).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    plan = json.loads(structure_plan.read_text())
    feature_plan = json.loads(Path(feature_plan).read_text()) if feature_plan else None
    base = structure_plan.parent
    parts = {item["name"]: item for item in plan.get("parts", [])}
    meshes = {}
    for name, item in parts.items():
        path = (base / item["visual"]).resolve()
        # Older structured exports stored the part folders at the asset root
        # while their plan used the newer ``parts/<name>`` prefix.  Accept
        # both layouts so the compiler can validate cached reconstructions.
        if not path.is_file() and str(item["visual"]).startswith("parts/"):
            path = (base / str(item["visual"])[len("parts/"):]).resolve()
        meshes[name] = _mesh(path)
    candidates = _interfaces(plan, feature_plan)
    report = {"schema_version": 1, "compiler": "thread_interface_compiler", "source_structure_plan": str(structure_plan), "source_hdf5": source_hdf5, "interfaces": [], "status": "passed"}
    generated_features = []
    neck_fragments = {}
    for item in candidates:
        try:
            normalized = _validate_interface(item, meshes, parts)
            report["interfaces"].append(normalized)
            if include_feature_geometry:
                generated_features.extend(_feature_pair(normalized))
            if normalized["parent_axial_missing_m"] > 1e-6:
                missing = normalized["parent_axial_missing_m"]
                axis = np.asarray(normalized["axis"], dtype=float)
                center = np.asarray(normalized["origin"], dtype=float) + axis * (normalized["engagement_height_m"] - missing / 2.0)
                neck = _cylinder_axis(normalized["crest_radius_m"] + 0.0015, missing, center, axis)
                neck_fragments[normalized["parent"]] = neck
                report["interfaces"][-1]["neck_extension"] = {"length_m": float(missing), "radius_m": float(normalized["crest_radius_m"] + 0.0015), "reason": "source whole mesh ended before declared engagement band"}
        except Exception as exc:
            report["interfaces"].append({"name": item.get("name"), "status": "failed", "reason": str(exc)})
            report["status"] = "failed"
    if report["status"] == "passed" and generated_features:
        try:
            compiled = compile_features(generated_features, parts.keys())
            report["feature_checks"] = compiled.checks
            report["feature_warnings"] = compiled.warnings
            if any(check.get("status") != "passed" for check in compiled.checks):
                report["status"] = "failed"
        except Exception as exc:
            report["status"] = "failed"
            report["feature_compile_error"] = str(exc)
            compiled = None
    else:
        compiled = None
    output.mkdir(parents=True)
    if compiled is not None:
        feature_root = output / "features"
        feature_root.mkdir()
        for record in compiled.features:
            directory = feature_root / record["id"]
            directory.mkdir()
            compiled.fragments[record["id"]].export(directory / "mesh.obj")
        compiled_scene = trimesh.Scene()
        for record in compiled.features:
            compiled_scene.add_geometry(compiled.fragments[record["id"]], node_name=record["id"])
        compiled_scene.export(output / "thread_features.glb")
        report["features"] = compiled.plan()["features"]
    combined_scene = trimesh.Scene()
    compiled_parts = []
    for name, source in meshes.items():
        combined = source.copy()
        if name in neck_fragments:
            combined = trimesh.util.concatenate((combined, neck_fragments[name]))
        if compiled is not None:
            for feature in compiled.features:
                if feature["part"] == name:
                    combined = trimesh.util.concatenate((combined, compiled.fragments[feature["id"]]))
        part_dir = output / "parts" / name
        part_dir.mkdir(parents=True)
        combined.export(part_dir / "mesh.obj")
        combined.export(part_dir / "mesh.ply")
        combined.export(part_dir / "mesh.glb")
        collision = part_dir / "collision.obj"
        with collision.open("w", encoding="utf-8") as handle:
            for vertex in combined.vertices:
                handle.write("v %.17g %.17g %.17g\n" % tuple(vertex))
            for face in combined.faces:
                handle.write("f %d %d %d\n" % tuple(np.asarray(face, dtype=int) + 1))
        combined_scene.add_geometry(combined, node_name=name,
                                    transform=np.asarray(parts[name].get("rest_transform", np.eye(4))))
        record = {
            "name": name,
            "visual": f"parts/{name}/mesh.obj",
            "collision": f"parts/{name}/collision.obj",
            "vertices": int(len(combined.vertices)),
            "faces": int(len(combined.faces)),
            "geometry_sha256": _digest_mesh(combined),
        }
        if (part_dir / "material.mtl").is_file():
            record["material"] = f"parts/{name}/material.mtl"
        if (part_dir / "material_0.png").is_file():
            record["texture"] = f"parts/{name}/material_0.png"
        compiled_parts.append(record)
    combined_scene.export(output / "thread_compiled_parts.glb")
    report["parts"] = compiled_parts
    normalized_joints = [copy.deepcopy(j) for j in plan.get("joints", [])
                         if j.get("type", j.get("relation")) not in {"screw", "thread"}]
    original_joints = {j["name"]: j for j in plan.get("joints", [])}
    for item in report["interfaces"]:
        if item.get("status") != "passed":
            continue
        normalized_joints.append({
            **original_joints.get(item["name"], {}),
            "name": item["name"],
            "type": "screw",
            "parent": item["parent"],
            "child": item["child"],
            "axis": item["axis"],
            "origin": item["origin"],
            "pitch_m": item["pitch_m"],
            "evidence": original_joints.get(item["name"], {}).get("evidence") or ["thread interface compiler"],
            "interface": {
                "turns": item["turns"],
                "male_radius_m": item["male_radius_m"],
                "female_radius_m": item["female_radius_m"],
                "ridge_height_m": item["ridge_height_m"],
                "clearance_m": item["clearance_m"],
                "engagement_height_m": item["engagement_height_m"],
            },
        })
    compiled_plan = {
        "schema_version": 1,
        "mode": "structure_only",
        "physics_pending": True,
        "physics_estimator": "usdcraft",
        "root": plan.get("root", next(iter(parts), None)),
        **{k: plan[k] for k in ("frame", "joint_frame", "features", "photo_visuals", "partition_method") if k in plan},
        "source_structure_plan": str(structure_plan),
        "source_hdf5": source_hdf5,
        "assembled_visual": "thread_compiled_parts.glb",
        "parts": [{
            "name": item["name"],
            "visual": item["visual"],
            "collision": item["collision"],
            "rest_transform": parts[item["name"]].get("rest_transform", np.eye(4).tolist()),
            "evidence": ["whole-object SAM3D mesh", "thread interface compiler"],
            **({"material": item["material"]} if item.get("material") else {}),
            **({"texture": item["texture"]} if item.get("texture") else {}),
        } for item in compiled_parts],
        "joints": normalized_joints,
        "collision_policy": "exact_visual_geometry",
        "thread_interface_report": "thread_interface_report.json",
        "feature_scope": "thread geometry and inferred neck extension only",
    }
    _write(output / "structure_plan.json", compiled_plan)
    report["structure_plan"] = "structure_plan.json"
    report["geometry_policy"] = "source whole mesh plus validated thread and missing-neck fragments"
    report["feature_geometry_included"] = bool(include_feature_geometry)
    report["physics_scope"] = "geometry only; mass, inertia, friction, and contacts remain downstream USDCraft"
    _write(output / "thread_interface_report.json", report)
    _write(output / "manifest.json", {"status": "thread_geometry_ready" if report["status"] == "passed" else "failed", "source_hdf5": source_hdf5, "report": "thread_interface_report.json"})
    return output, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure_plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-plan", type=Path)
    parser.add_argument("--source-hdf5")
    args = parser.parse_args()
    output, report = compile_thread_plan(args.structure_plan, args.output, args.feature_plan, args.source_hdf5)
    print(output)
    print(json.dumps({"status": report["status"], "interfaces": report["interfaces"]}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["status"] == "passed" else 2)


if __name__ == "__main__":
    main()
