#!/usr/bin/env python3
"""Compile declarative geometric interaction features into mesh fragments.

The compiler is deliberately independent of an episode, an object name, and a
physics SDK.  An upstream observer supplies feature hypotheses in a small
ontology.  This module validates those hypotheses, creates deterministic
geometry fragments, and emits relation candidates for the later physics
stage.  It never estimates mass, inertia, friction, or contact parameters.

Feature coordinates are local to the owning part.  Every feature needs
evidence and a confidence value.  A low-confidence or hidden feature is still
recorded, but the compiler marks its geometry as inferred so downstream gates
can require review or keep a candidate set.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import trimesh


FEATURE_KINDS = {
    "thread", "screw", "hinge", "slider", "guide", "button", "rocker", "knob",
    "handle", "cavity", "panel", "fastener",
}
RELATION_KINDS = {"thread", "screw", "hinge", "slider", "guide", "button", "rocker", "knob"}


class FeatureCompileError(ValueError):
    """Raised when a feature cannot be compiled without inventing geometry."""


def _finite_number(value, name, *, positive=False, nonnegative=False):
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise FeatureCompileError(f"{name} must be a finite number")
    value = float(value)
    if positive and value <= 0:
        raise FeatureCompileError(f"{name} must be > 0")
    if nonnegative and value < 0:
        raise FeatureCompileError(f"{name} must be >= 0")
    return value


def _vector(value, name, *, unit=False):
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise FeatureCompileError(f"{name} must be a finite 3-vector")
    norm = float(np.linalg.norm(array))
    if norm < 1e-9:
        raise FeatureCompileError(f"{name} must be non-zero")
    if unit and not np.isclose(norm, 1.0, atol=1e-5):
        raise FeatureCompileError(f"{name} must be a unit vector")
    return array / norm if unit else array


def _point(value, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise FeatureCompileError(f"{name} must be a finite 3-vector")
    return array


def _evidence(feature):
    evidence = feature.get("evidence")
    if isinstance(evidence, dict):
        evidence = [evidence]
    if not isinstance(evidence, list) or not evidence:
        raise FeatureCompileError(
            f"Feature {feature.get('id', '<unnamed>')} needs non-empty evidence"
        )
    for item in evidence:
        if not isinstance(item, (str, dict)):
            raise FeatureCompileError("Feature evidence entries must be strings or objects")
    return copy.deepcopy(evidence)


def _frame(axis):
    """Return a rotation whose local z axis points along ``axis``."""
    axis = _vector(axis, "axis", unit=True)
    helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(helper, axis)
    x /= np.linalg.norm(x)
    y = np.cross(axis, x)
    return np.column_stack((x, y, axis))


def _orient(mesh, feature):
    axis = _vector(feature.get("axis", [0, 0, 1]), "axis", unit=True)
    origin = _point(feature.get("origin", [0, 0, 0]), "origin")
    transform = np.eye(4)
    transform[:3, :3] = _frame(axis)
    transform[:3, 3] = origin
    mesh.apply_transform(transform)
    return mesh


def _coloured(mesh, colour):
    value = np.asarray(colour if colour is not None else [180, 180, 180, 255], dtype=float)
    if value.shape == (3,):
        value = np.r_[value, 255]
    if value.shape != (4,) or not np.isfinite(value).all():
        raise FeatureCompileError("color must contain three or four finite values")
    mesh.visual.vertex_colors = np.tile(np.rint(np.clip(value, 0, 255)).astype(np.uint8), (len(mesh.vertices), 1))
    return mesh


def _tube_along_helix(radius, tube_radius, pitch, turns, handedness, samples, sides):
    """Create a closed tube around a helix in the local z frame."""
    theta = np.linspace(0.0, handedness * turns * 2.0 * math.pi, samples)
    z = pitch * theta / (2.0 * math.pi)
    centers = np.column_stack((radius * np.cos(theta), radius * np.sin(theta), z))
    vertices = []
    for i, point in enumerate(centers):
        if i == 0:
            tangent = centers[1] - centers[0]
        elif i == len(centers) - 1:
            tangent = centers[-1] - centers[-2]
        else:
            tangent = centers[i + 1] - centers[i - 1]
        tangent /= np.linalg.norm(tangent)
        radial = np.array([math.cos(theta[i]), math.sin(theta[i]), 0.0])
        normal = radial - tangent * float(np.dot(radial, tangent))
        normal /= np.linalg.norm(normal)
        binormal = np.cross(tangent, normal)
        for j in range(sides):
            angle = 2.0 * math.pi * j / sides
            vertices.append(point + tube_radius * (math.cos(angle) * normal + math.sin(angle) * binormal))
    faces = []
    for i in range(samples - 1):
        for j in range(sides):
            a = i * sides + j
            b = i * sides + (j + 1) % sides
            c = (i + 1) * sides + (j + 1) % sides
            d = (i + 1) * sides + j
            faces.extend(((a, b, c), (a, c, d)))
    # Cap the two ends so the fragment is watertight for later collision work.
    vertices.extend((centers[0], centers[-1]))
    start, end = len(vertices) - 2, len(vertices) - 1
    for j in range(sides):
        nxt = (j + 1) % sides
        faces.append((start, nxt, j))
        a = (samples - 1) * sides + j
        b = (samples - 1) * sides + nxt
        faces.append((end, a, b))
    return trimesh.Trimesh(np.asarray(vertices), np.asarray(faces), process=False)


def _annulus(outer, inner, depth, sections=64):
    theta = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
    xy = np.column_stack((np.cos(theta), np.sin(theta)))
    vertices = np.vstack((
        np.c_[outer * xy, np.zeros(sections)],
        np.c_[inner * xy, np.zeros(sections)],
        np.c_[outer * xy, np.full(sections, depth)],
        np.c_[inner * xy, np.full(sections, depth)],
    ))
    faces = []
    for i in range(sections):
        j = (i + 1) % sections
        # opening rim, inner wall, outer wall, and rear annulus
        faces.extend(((i, j, sections + j), (i, sections + j, sections + i)))
        faces.extend(((2 * sections + i, 3 * sections + i, 3 * sections + j),
                      (2 * sections + i, 3 * sections + j, 2 * sections + j)))
        faces.extend(((i, 2 * sections + i, 2 * sections + j), (i, 2 * sections + j, j)))
        faces.extend(((sections + i, sections + j, 3 * sections + j),
                      (sections + i, 3 * sections + j, 3 * sections + i)))
    return trimesh.Trimesh(vertices, np.asarray(faces), process=False)


def _compile_mesh(feature):
    kind = feature["kind"]
    if kind in {"thread", "screw"}:
        radius = _finite_number(feature.get("radius_m"), "radius_m", positive=True)
        pitch = _finite_number(feature.get("pitch_m"), "pitch_m", positive=True)
        turns = _finite_number(feature.get("turns"), "turns", positive=True)
        height = _finite_number(feature.get("ridge_height_m", pitch * 0.22), "ridge_height_m", positive=True)
        handedness = feature.get("handedness", 1)
        if handedness not in (-1, 1):
            raise FeatureCompileError("handedness must be 1 or -1")
        samples = max(48, int(math.ceil(turns * 48)))
        mesh = _tube_along_helix(radius, height, pitch, turns, handedness, samples, 8)
    elif kind == "hinge":
        radius = _finite_number(feature.get("radius_m"), "radius_m", positive=True)
        length = _finite_number(feature.get("length_m"), "length_m", positive=True)
        mesh = trimesh.creation.cylinder(radius=radius, height=length, sections=48)
    elif kind in {"slider", "guide", "panel"}:
        length = _finite_number(feature.get("length_m"), "length_m", positive=True)
        width = _finite_number(feature.get("width_m"), "width_m", positive=True)
        height = _finite_number(feature.get("height_m"), "height_m", positive=True)
        mesh = trimesh.creation.box(extents=[width, height, length])
    elif kind in {"button", "rocker", "knob", "fastener"}:
        radius = _finite_number(feature.get("radius_m"), "radius_m", positive=True)
        height = _finite_number(feature.get("height_m"), "height_m", positive=True)
        mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=48)
    elif kind == "handle":
        length = _finite_number(feature.get("length_m"), "length_m", positive=True)
        radius = _finite_number(feature.get("radius_m"), "radius_m", positive=True)
        mesh = trimesh.creation.cylinder(radius=radius, height=length, sections=32)
        for sign in (-1.0, 1.0):
            cap = trimesh.creation.icosphere(subdivisions=2, radius=radius)
            cap.apply_translation([0, 0, sign * length / 2.0])
            mesh = trimesh.util.concatenate((mesh, cap))
    elif kind == "cavity":
        outer = _finite_number(feature.get("outer_radius_m"), "outer_radius_m", positive=True)
        inner = _finite_number(feature.get("inner_radius_m"), "inner_radius_m", positive=True)
        depth = _finite_number(feature.get("depth_m"), "depth_m", positive=True)
        if inner >= outer:
            raise FeatureCompileError("inner_radius_m must be smaller than outer_radius_m")
        mesh = _annulus(outer, inner, depth)
    else:  # pragma: no cover - guarded by validate_feature
        raise FeatureCompileError(f"Unsupported feature kind: {kind}")
    return _coloured(_orient(mesh, feature), feature.get("color"))


def validate_feature(feature, part_names):
    if not isinstance(feature, dict):
        raise FeatureCompileError("Each feature must be an object")
    feature_id = feature.get("id")
    if not isinstance(feature_id, str) or not feature_id or any(c.isspace() for c in feature_id):
        raise FeatureCompileError("Feature id must be a non-empty token")
    kind = feature.get("kind")
    if kind not in FEATURE_KINDS:
        raise FeatureCompileError(f"Feature {feature_id} has unsupported kind {kind!r}")
    part = feature.get("part")
    if part not in part_names:
        raise FeatureCompileError(f"Feature {feature_id} references unknown part {part!r}")
    mate_part = feature.get("mate_part", feature.get("other_part"))
    if mate_part is not None and mate_part not in part_names:
        raise FeatureCompileError(f"Feature {feature_id} references unknown mate_part {mate_part!r}")
    if mate_part == part:
        raise FeatureCompileError(f"Feature {feature_id} cannot mate with its owning part")
    operation = feature.get("operation", "add")
    if operation not in {"add", "subtract", "replace"}:
        raise FeatureCompileError(f"Feature {feature_id} has unsupported operation {operation!r}")
    if operation != "add" and kind != "cavity":
        raise FeatureCompileError(f"Only cavity features support {operation} operation")
    confidence = _finite_number(feature.get("confidence"), "confidence")
    if not 0.0 <= confidence <= 1.0:
        raise FeatureCompileError("confidence must be in [0, 1]")
    evidence = _evidence(feature)
    _point(feature.get("origin", [0, 0, 0]), "origin")
    if kind not in {"panel", "cavity"}:
        _vector(feature.get("axis", [0, 0, 1]), "axis", unit=True)
    _compile_mesh(feature)
    if kind in {"thread", "screw"}:
        if feature.get("mode", "male") not in {"male", "female"}:
            raise FeatureCompileError("thread mode must be male or female")
        host_radius = feature.get("host_radius_m")
        if host_radius is not None:
            host_radius = _finite_number(host_radius, "host_radius_m", positive=True)
            radius = float(feature["radius_m"])
            ridge_height = float(feature.get("ridge_height_m", feature["pitch_m"] * 0.22))
            if radius + ridge_height > host_radius + 1e-9:
                raise FeatureCompileError(
                    f"Feature {feature_id} thread crest exceeds host_radius_m"
                )
        host_axis_range = feature.get("host_axis_range_m")
        if host_axis_range is not None:
            limits = np.asarray(host_axis_range, dtype=float)
            if limits.shape != (2,) or not np.isfinite(limits).all() or limits[1] <= limits[0]:
                raise FeatureCompileError("host_axis_range_m must be an increasing finite pair")
            axis = _vector(feature.get("axis", [0, 0, 1]), "axis", unit=True)
            origin = _point(feature.get("origin", [0, 0, 0]), "origin")
            start = float(origin @ axis)
            pitch = float(feature["pitch_m"])
            turns = float(feature["turns"])
            ridge_height = float(feature.get("ridge_height_m", pitch * 0.22))
            end = start + pitch * turns
            if start - ridge_height < limits[0] - 1e-9 or end + ridge_height > limits[1] + 1e-9:
                raise FeatureCompileError(
                    f"Feature {feature_id} thread exceeds host_axis_range_m"
                )
    if kind in {"slider", "guide"}:
        travel = _finite_number(feature.get("travel_m", 0.0), "travel_m", nonnegative=True)
        if travel == 0 and kind == "slider":
            raise FeatureCompileError("slider requires non-zero travel_m")
    if kind in {"button", "rocker", "knob"}:
        motion_type = feature.get("motion_type")
        if kind in {"rocker", "knob"} and motion_type is None:
            motion_type = "revolute"
        if motion_type not in {"revolute", "prismatic"}:
            raise FeatureCompileError(
                f"Feature {feature_id} requires motion_type='revolute' or 'prismatic'"
            )
        limits = feature.get("limits", feature.get("range"))
        if kind == "knob":
            if motion_type != "revolute":
                raise FeatureCompileError("A rotary knob requires revolute motion")
        elif motion_type == "revolute":
            if not isinstance(limits, (list, tuple)) or len(limits) != 2:
                raise FeatureCompileError(f"Feature {feature_id} revolute motion requires limits")
            lower = _finite_number(limits[0], "limits[0]")
            upper = _finite_number(limits[1], "limits[1]")
            if upper <= lower:
                raise FeatureCompileError(f"Feature {feature_id} limits must have positive range")
        else:
            travel = _finite_number(feature.get("travel_m", feature.get("stroke_m", 0.0)), "travel_m", positive=True)
            if limits is not None:
                if not isinstance(limits, (list, tuple)) or len(limits) != 2:
                    raise FeatureCompileError(f"Feature {feature_id} prismatic limits must have two values")
                if float(limits[1]) <= float(limits[0]):
                    raise FeatureCompileError(f"Feature {feature_id} limits must have positive range")
    return {"id": feature_id, "kind": kind, "part": part, "confidence": confidence, "evidence": evidence}


def apply_feature_operations(mesh, features):
    """Apply deterministic host edits declared by geometry features.

    ``subtract`` is intentionally limited to a cavity primitive.  It removes
    host triangles whose centroids lie inside the declared local cylinder and
    leaves the generated cavity wall to be added as a normal feature fragment.
    This avoids an opaque external boolean engine and makes the edit auditable.
    """
    mesh = mesh.copy()
    for feature in features:
        if feature.get("operation", "add") != "subtract":
            continue
        if feature.get("kind") != "cavity":
            raise FeatureCompileError("Only cavity subtraction is supported")
        axis = _vector(feature.get("axis", [0, 0, 1]), "axis", unit=True)
        origin = _point(feature.get("origin", [0, 0, 0]), "origin")
        rotation = _frame(axis)
        depth = _finite_number(feature.get("depth_m"), "depth_m", positive=True)
        inner = _finite_number(feature.get("inner_radius_m"), "inner_radius_m", positive=True)
        outer = _finite_number(feature.get("outer_radius_m"), "outer_radius_m", positive=True)
        centers = mesh.triangles_center
        local = (centers - origin) @ rotation
        radial = np.linalg.norm(local[:, :2], axis=1)
        # Remove only the sealing face at the cavity mouth.  Testing every
        # triangle centre across the cavity depth erases cylindrical neck
        # walls because their centres can also fall inside inner_radius_m.
        mouth = np.abs(local[:, 2]) <= max(1e-7, depth * 1e-5)
        outward = np.einsum("ij,j->i", mesh.face_normals, axis) < -0.8
        remove = mouth & outward & (radial <= outer + max(1e-7, outer * 1e-5))
        mesh.update_faces(~remove)
        mesh.remove_unreferenced_vertices()
    return mesh


def _relation(feature):
    kind = feature["kind"]
    axis = _vector(feature.get("axis", [0, 0, 1]), "axis", unit=True).tolist()
    relation = {"feature_id": feature["id"], "part": feature["part"], "axis": axis}
    mate_part = feature.get("mate_part", feature.get("other_part"))
    if mate_part is not None:
        relation["mate_part"] = mate_part
    if kind in {"thread", "screw"}:
        relation.update({"type": "screw", "pitch_m": float(feature["pitch_m"]),
                         "turns": float(feature["turns"]), "mode": feature.get("mode", "male")})
    elif kind == "hinge":
        relation.update({"type": "revolute", "limits": feature.get("limits")})
    elif kind in {"slider", "guide"}:
        relation.update({"type": "prismatic", "travel_m": float(feature.get("travel_m", 0.0))})
    elif kind in {"button", "rocker", "knob"}:
        motion_type = feature.get("motion_type")
        if motion_type is None:
            motion_type = "revolute" if kind in {"rocker", "knob"} else "prismatic"
        relation.update({"type": motion_type})
        limits = feature.get("limits", feature.get("range"))
        if kind == "knob":
            relation["continuous"] = True
        elif limits is not None:
            relation["limits"] = list(limits)
        if motion_type == "prismatic":
            relation["travel_m"] = float(feature.get("travel_m", feature.get("stroke_m", 0.0)))
    return relation


def check_feature_relations(features):
    """Check paired thread hypotheses before they reach the physics stage.

    A thread pair is identified with the same ``pair_id``.  The check is
    intentionally geometric and dimensionless apart from the declared SI
    values.  It catches the common failure where only a cap's decorative
    ridges exist, or where the two parts cannot mate by pitch, axis, or radius.
    """
    groups = {}
    for feature in features:
        if feature.get("kind") not in {"thread", "screw"} or feature.get("pair_id") is None:
            continue
        groups.setdefault(feature["pair_id"], []).append(feature)
    checks = []
    for pair_id, group in sorted(groups.items()):
        check = {"pair_id": pair_id, "kind": "thread_pair", "status": "passed"}
        if len(group) != 2:
            check.update(status="insufficient_evidence", reason="thread pair needs exactly two features",
                         feature_ids=[f["id"] for f in group])
            checks.append(check)
            continue
        modes = {feature.get("mode", "male") for feature in group}
        if modes != {"male", "female"}:
            check.update(status="failed", reason="pair must contain one male and one female thread",
                         feature_ids=[f["id"] for f in group])
            checks.append(check)
            continue
        male = next(feature for feature in group if feature.get("mode", "male") == "male")
        female = next(feature for feature in group if feature.get("mode", "male") == "female")
        male_axis = _vector(male.get("axis", [0, 0, 1]), "axis", unit=True)
        female_axis = _vector(female.get("axis", [0, 0, 1]), "axis", unit=True)
        pitch_error = abs(float(male["pitch_m"]) - float(female["pitch_m"]))
        pitch_tolerance = max(1e-6, 0.02 * max(float(male["pitch_m"]), float(female["pitch_m"])))
        axis_alignment = abs(float(np.dot(male_axis, female_axis)))
        axis_ok = axis_alignment >= 0.995
        radial_clearance = float(female["radius_m"]) - (
            float(male["radius_m"]) + float(male.get("ridge_height_m", float(male["pitch_m"]) * 0.22))
        )
        required_clearance = max(1e-5, float(male.get("clearance_m", female.get("clearance_m", 0.0001))))
        origin_delta = _point(female.get("origin", [0, 0, 0]), "origin") - _point(male.get("origin", [0, 0, 0]), "origin")
        axial_delta = abs(float(np.dot(origin_delta, male_axis)))
        radial_delta = float(np.linalg.norm(origin_delta - np.dot(origin_delta, male_axis) * male_axis))
        origin_tolerance = max(float(male["pitch_m"]), float(female["pitch_m"]),
                               float(male.get("origin_tolerance_m", 0.0)),
                               float(female.get("origin_tolerance_m", 0.0)))
        check.update(
            feature_ids=[male["id"], female["id"]],
            male=male["id"], female=female["id"],
            pitch_m={"male": float(male["pitch_m"]), "female": float(female["pitch_m"]), "error": pitch_error,
                     "tolerance": pitch_tolerance},
            axis_alignment=axis_alignment,
            radial_clearance_m=radial_clearance,
            required_clearance_m=required_clearance,
            origin_delta_m={"axial": axial_delta, "radial": radial_delta, "tolerance": origin_tolerance},
        )
        failures = []
        if pitch_error > pitch_tolerance:
            failures.append("pitch mismatch")
        if not axis_ok:
            failures.append("axis mismatch")
        if radial_clearance < required_clearance:
            failures.append("male thread exceeds female clearance")
        if radial_delta > origin_tolerance:
            failures.append("thread axes are not colocated")
        if failures:
            check["status"] = "failed"
            check["reason"] = "; ".join(failures)
        checks.append(check)
    return checks


@dataclass
class FeatureCompilation:
    features: list[dict]
    meshes: dict[str, list[trimesh.Trimesh]]
    fragments: dict[str, trimesh.Trimesh]
    relations: list[dict]
    checks: list[dict]
    warnings: list[str]

    def plan(self):
        return {
            "schema_version": 1,
            "compiler": "geometry_feature_compiler",
            "features": copy.deepcopy(self.features),
            "relations": copy.deepcopy(self.relations),
            "checks": copy.deepcopy(self.checks),
            "warnings": list(self.warnings),
            "geometry_scope": "parametric feature fragments in owning-part coordinates",
            "physics_scope": "none; mass, inertia, friction, and contacts remain downstream",
        }


def compile_features(features: Iterable[dict] | None, part_names: Iterable[str]) -> FeatureCompilation:
    part_names = list(part_names)
    features = list(features or [])
    ids = set()
    records, meshes, fragments, relations, warnings = [], {name: [] for name in part_names}, {}, [], []
    for raw in features:
        record = validate_feature(raw, part_names)
        if record["id"] in ids:
            raise FeatureCompileError(f"Duplicate feature id {record['id']}")
        ids.add(record["id"])
        mesh = _compile_mesh(raw)
        record = {**copy.deepcopy(raw), **record,
                  "geometry": "generated", "mesh_vertices": int(len(mesh.vertices)),
                  "mesh_faces": int(len(mesh.faces)), "source": raw.get("source", "hypothesis"),
                  "watertight": bool(mesh.is_watertight),
                  "finite_geometry": bool(np.isfinite(mesh.vertices).all())}
        if raw["kind"] == "knob":
            record["continuous"] = True
            for key in ("limits", "range", "lower", "upper"):
                record.pop(key, None)
        if raw["kind"] in {"thread", "screw"}:
            record["crest_radius_m"] = float(raw["radius_m"]) + float(
                raw.get("ridge_height_m", raw["pitch_m"] * 0.22)
            )
        if not record["watertight"] or not record["finite_geometry"]:
            warning = f"Feature {record['id']} generated a non-closed or non-finite fragment"
            warnings.append(warning)
            record["review_required"] = True
        if raw.get("confidence", 0.0) < 0.6:
            warning = f"Feature {record['id']} has confidence below 0.6"
            warnings.append(warning)
            record["review_required"] = True
        if raw.get("hidden", False):
            warning = f"Feature {record['id']} is hidden/inferred; geometry is a hypothesis"
            warnings.append(warning)
            record["review_required"] = True
        if raw["kind"] in RELATION_KINDS and not raw.get("mate_part", raw.get("other_part")):
            warning = f"Feature {record['id']} has no mate_part; relation is unpaired"
            warnings.append(warning)
            record["review_required"] = True
        if raw.get("mode") == "female" and raw["kind"] in {"thread", "screw"}:
            warning = f"Feature {record['id']} female thread needs a subtractive host surface"
            warnings.append(warning)
            record["requires_boolean_host"] = True
        meshes[raw["part"]].append(mesh)
        fragments[raw["id"]] = mesh
        if raw["kind"] in RELATION_KINDS:
            relations.append(_relation(raw))
        records.append(record)
    checks = check_feature_relations(records)
    for check in checks:
        if check["status"] != "passed":
            warnings.append(f"Thread pair {check['pair_id']}: {check['status']} ({check.get('reason', 'review required')})")
    return FeatureCompilation(records, meshes, fragments, relations, checks, warnings)


def write_outputs(compilation: FeatureCompilation, output: Path):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    combined = trimesh.Scene()
    feature_index = {}
    for record in compilation.features:
        directory = output / record["id"]
        directory.mkdir()
        mesh = compilation.fragments[record["id"]]
        mesh.export(directory / "mesh.obj")
        combined.add_geometry(mesh, node_name=record["id"])
        feature_index[record["id"]] = {"mesh": f"{record['id']}/mesh.obj", "part": record["part"]}
    combined.export(output / "features.glb")
    plan = compilation.plan()
    plan["feature_index"] = feature_index
    (output / "feature_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path, help="JSON object with parts and features, or a feature list")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.features.read_text())
    if isinstance(payload, list):
        raise SystemExit("A JSON object with a parts array is required")
    parts = payload.get("parts", [])
    part_names = [p["name"] if isinstance(p, dict) else p for p in parts]
    compilation = compile_features(payload.get("features", []), part_names)
    write_outputs(compilation, args.output)
    print(json.dumps(compilation.plan(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
