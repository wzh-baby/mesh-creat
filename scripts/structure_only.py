#!/usr/bin/env python3
"""Build a structure-only articulated asset handoff.

The default path resolves one complete, textured SAM3D surface and partitions
its triangles into the observed parts. It deliberately emits no mass, inertia,
friction, collision proxy, or USDCraft SDK output. The resulting
structure_plan.json is the handoff to the physics-only USDCraft stage.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh

from build_hybrid_asset import (
    ROOT,
    digest,
    export_surface,
    matrix,
    prepare_visuals,
    world_proxies,
    write_json,
)
from hybrid_multiview import appearance_mode, resolve_sources, validate_contract
from geometry_feature_compiler import apply_feature_operations, compile_features
from hybrid_surface import SourceSurface
from state_relation_compiler import compile_state_tracking
from assembly_geometry_gate import apply_scene_corrections, prepare as prepare_assembly
from structure_operator_dispatch import compile_required_operators


def prepare_proxy_visuals(config, base, proxies):
    """Use closed structural parts as topology and whole SAM3D as appearance.

    A nearest-surface face partition cuts the source shell and creates open
    boundaries at every part interface.  For the explicit topology mode, the
    observed structural nodes supply closed part geometry while the complete
    SAM3D surface supplies vertex colours through nearest surface projection.
    This keeps the whole-object appearance source and makes every articulated
    part a valid solid for later collision generation.
    """
    source_path = Path(config["source_mesh"])
    if not source_path.is_absolute():
        source_path = (base / source_path).resolve()
    source_scene = trimesh.load(source_path, force="scene", process=False)
    source_surface = SourceSurface(source_scene.dump())
    asset_to_source = np.linalg.inv(matrix(config.get("source_to_asset", np.eye(4).tolist())))
    meshes, labels, provenance = [], [], []
    for index, part in enumerate(config["parts"]):
        owned = proxies.get(part["name"], []) if proxies else []
        if not owned:
            raise ValueError(f"WHOLE_MESH_EMPTY_STRUCTURE_PROXY: {part['name']}")
        mesh = trimesh.util.concatenate([item.copy() for item in owned])
        source_vertices = trimesh.transform_points(mesh.vertices, asset_to_source)
        mesh.visual.vertex_colors = np.clip(
            np.rint(source_surface.project(source_vertices) * 255), 0, 255
        ).astype(np.uint8)
        meshes.append(mesh)
        labels.append(np.full(len(mesh.faces), index, dtype=np.int32))
        provenance.append({
            "path": str(source_path),
            "sha256": digest(source_path),
            "source_faces": int(len(source_surface.faces)),
            "output_faces": int(len(mesh.faces)),
            "topology_source": "structure_proxy",
            "appearance_source": "whole_sam3d_surface",
        })
    return trimesh.util.concatenate(meshes), np.concatenate(labels), provenance


def assemble_structural_scene(config, base, output, source_path):
    """Keep the fitted structural node graph and colour it from the whole surface."""
    structure_path = Path(config["structure_mesh"])
    if not structure_path.is_absolute():
        structure_path = (base / structure_path).resolve()
    source_scene = trimesh.load(source_path, force="scene", process=False)
    source_surface = SourceSurface(source_scene.dump())
    structure = trimesh.load(structure_path, force="scene", process=False)
    structure_to_asset = matrix(config["structure_to_asset"])
    structure.apply_transform(structure_to_asset)
    apply_scene_corrections(config, structure)
    source_to_asset = matrix(config.get("source_to_asset", np.eye(4).tolist()))
    asset_to_source = np.linalg.inv(source_to_asset)
    for node in structure.graph.nodes_geometry:
        transform, key = structure.graph.get(node, frame_from="world")
        geometry = structure.geometry[key]
        asset_vertices = trimesh.transform_points(geometry.vertices, transform)
        source_vertices = trimesh.transform_points(asset_vertices, asset_to_source)
        geometry.visual.vertex_colors = np.clip(
            np.rint(source_surface.project(source_vertices) * 255), 0, 255
        ).astype(np.uint8)
    path = output / "assembled_structure.glb"
    structure.export(path)
    return path


def _validate_structure_config(config):
    if config.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")
    if config.get("base_mode", "fixed") not in ("fixed", "kinematic", "floating"):
        raise ValueError("Invalid base_mode")
    parts = config.get("parts")
    joints = config.get("joints", [])
    if not isinstance(parts, list) or not parts:
        raise ValueError("Structure-only config requires parts")
    names = [part.get("name") for part in parts]
    if any(not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in names):
        raise ValueError("Parts require unique ASCII identifiers")
    if len(set(names)) != len(names):
        raise ValueError("Parts require unique names")
    root = config.get("root")
    if root not in names:
        raise ValueError("Missing root part")
    mode = appearance_mode(config)
    for part in parts:
        if "rest_transform" not in part:
            raise ValueError(f"Part {part['name']} is missing rest_transform")
        transform = matrix(part["rest_transform"])
        if not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6):
            raise ValueError(f"Part {part['name']} rest_transform must be rigid")
        if not part.get("evidence"):
            raise ValueError(f"Part {part['name']} needs structural evidence")
        if mode == "per_part" and not part.get("visual_source") and not part.get("multiview"):
            raise ValueError(f"Part {part['name']} needs visual_source or multiview")
        rule = part.get("ownership_rule")
        if rule is not None:
            if not isinstance(rule, dict) or rule.get("kind") != "axis_threshold":
                raise ValueError(f"Part {part['name']} has an unsupported ownership_rule")
            axis = np.asarray(rule.get("axis"), dtype=float)
            if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-9:
                raise ValueError(f"Part {part['name']} ownership_rule axis must be finite and non-zero")
            if type(rule.get("threshold")) not in (int, float) or not np.isfinite(float(rule["threshold"])):
                raise ValueError(f"Part {part['name']} ownership_rule threshold must be finite")
    parents = {}
    joint_names = set()
    for joint in joints:
        name = joint.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in joint_names:
            raise ValueError("Invalid or duplicate joint name")
        joint_names.add(name)
        parent, child = joint.get("parent"), joint.get("child")
        if parent not in names or child not in names or child == root or child in parents:
            raise ValueError("Invalid joint parent/child")
        relation = joint.get("type", joint.get("relation", "fixed"))
        if relation not in ("revolute", "prismatic", "fixed", "screw", "thread"):
            raise ValueError(f"Unsupported structural relation: {relation}")
        if relation != "fixed":
            axis = np.asarray(joint.get("axis"), dtype=float)
            if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1):
                raise ValueError(f"Joint {name} axis must be a unit vector")
            if relation in ("screw", "thread"):
                pitch = joint.get("pitch_m")
                if type(pitch) not in (int, float) or not np.isfinite(pitch) or pitch <= 0:
                    raise ValueError(f"Joint {name} requires positive pitch_m")
        parents[child] = parent
    for name in names:
        seen = set()
        node = name
        while node != root:
            if node in seen or node not in parents:
                raise ValueError("Part graph must be a connected tree")
            seen.add(node)
            node = parents[node]
    if mode == "whole":
        if not config.get("source_mesh") and not config.get("multiview"):
            raise ValueError("WHOLE_MESH_SOURCE_REQUIRED: whole appearance needs source_mesh or multiview")
    elif mode == "per_part":
        if joints and any(not part.get("visual_source") and not part.get("multiview") for part in parts):
            raise ValueError("PER_PART_SOURCE_REQUIRED: every articulated part needs an explicit appearance source")
    else:
        raise ValueError("visual_mode must be whole or per_part")
    validate_contract(config)
    relations = config.get("assembly_relations", [])
    if not isinstance(relations, list):
        raise ValueError("assembly_relations must be a list")
    for relation in relations:
        if not isinstance(relation, dict) or relation.get("kind") not in ("front_mounted", "mounted_protrusion"):
            raise ValueError("assembly_relations contain an unsupported relation")
        if not relation.get("support_node") or not relation.get("moving_node"):
            raise ValueError("assembly relations require support_node and moving_node")
    # Features are declarative geometry hypotheses.  They are compiled by one
    # generic compiler and do not introduce mass, inertia, or contact fields.
    compile_features(config.get("features", []), names)


def _relative_joints(config):
    from scipy.spatial.transform import Rotation

    transforms = {part["name"]: matrix(part["rest_transform"]) for part in config["parts"]}
    result = []
    for joint in config.get("joints", []):
        relative = np.linalg.inv(transforms[joint["parent"]]) @ transforms[joint["child"]]
        result.append({
            **copy.deepcopy(joint),
            "xyz": relative[:3, 3].tolist(),
            "rpy": Rotation.from_matrix(relative[:3, :3]).as_euler("xyz").tolist(),
        })
    return result


def assign_rotary_controls(config, compilation, proxies):
    """Give an additive control its own rotating link when its owner is the housing."""
    by_name = {part["name"]: part for part in config["parts"]}
    for feature in compilation.features:
        if feature["kind"] != "knob" or feature.get("mate_part") or feature.get("other_part"):
            continue
        owner = feature["part"]
        joint = next((j for j in config.get("joints", []) if j["child"] == owner and j["type"] == "revolute"), None)
        if joint and (owner == feature["id"] or joint.get("feature_id") == feature["id"]):
            feature["mate_part"] = joint["parent"]
        else:
            name = feature["id"] if feature["id"] not in by_name else feature["id"] + "_control"
            if name in by_name:
                raise ValueError(f"Ambiguous rotary control part {name}")
            part = dict(name=name, rest_transform=by_name[owner]["rest_transform"], evidence=feature["evidence"])
            config["parts"].append(part)
            by_name[name] = part
            mesh = compilation.fragments[feature["id"]]
            compilation.meshes[owner].remove(mesh)
            compilation.meshes[name] = [mesh]
            if proxies:
                proxy = mesh.copy()
                proxy.apply_transform(matrix(part["rest_transform"]))
                proxies[name] = [proxy]
            feature.update(part=name, mate_part=owner)
        for relation in compilation.relations:
            if relation["feature_id"] == feature["id"]:
                relation.update(part=feature["part"], mate_part=feature["mate_part"])


def _face_ownership_report(mesh, labels, parts):
    """Record lossless ownership of the original whole-object triangles."""
    labels = np.asarray(labels, dtype=np.int64)
    source_faces = int(len(mesh.faces))
    shape_ok = labels.shape == (source_faces,)
    range_ok = bool(not len(labels) or (labels.min() >= 0 and labels.max() < len(parts)))
    rows = []
    for index, part in enumerate(parts):
        face_count = int(np.count_nonzero(labels == index)) if shape_ok else 0
        rows.append({
            "part": part["name"],
            "source_faces": face_count,
            "source_face_ratio": 0.0 if source_faces == 0 else face_count / source_faces,
        })
    assigned = int(np.count_nonzero(labels >= 0)) if shape_ok else 0
    return {
        "source_faces": source_faces,
        "assigned_faces": assigned,
        "unassigned_faces": source_faces - assigned,
        "coverage_ratio": 1.0 if source_faces == 0 else assigned / source_faces,
        "parts": rows,
        "status": "passed" if shape_ok and range_ok and assigned == source_faces and all(row["source_faces"] > 0 for row in rows) else "failed",
        "method": "whole_mesh_triangle_ownership_from_structural_proxies",
    }


def _feature_detail_report(features, part_names, labels, source_face_count):
    """Make explicit which evidence-backed details were compiled."""
    labels = np.asarray(labels, dtype=np.int64)
    index = {name: i for i, name in enumerate(part_names)}
    details = []
    for feature in features:
        part = feature["part"]
        host_faces = int(np.count_nonzero(labels == index[part])) if part in index else 0
        generated_faces = int(feature.get("mesh_faces", 0))
        details.append({
            "id": feature["id"],
            "kind": feature["kind"],
            "part": part,
            "source_host_faces": host_faces,
            "generated_faces": generated_faces,
            "evidence": feature.get("evidence", []),
            "confidence": feature.get("confidence"),
            "status": "passed" if host_faces > 0 and generated_faces > 0 else "failed",
        })
    return {
        "source_faces": int(source_face_count),
        "features": details,
        "status": "passed" if all(item["status"] == "passed" for item in details) else "failed",
    }


def build(config_path, override=None):
    config_path = Path(config_path).resolve()
    original = json.loads(config_path.read_text())
    _validate_structure_config(original)
    base = config_path.parent
    output = Path(override).resolve() if override else (base / original["output"]).resolve()
    if output.exists():
        raise FileExistsError(output)
    config, reconstruction = resolve_sources(original, base, output)
    _validate_structure_config(config)
    config, assembly_geometry = prepare_assembly(config, base)
    _validate_structure_config(config)
    feature_compilation = compile_features(
        config.get("features", []), [part["name"] for part in config["parts"]]
    )
    evidence_ids = [
        record.get("id") for record in config.get("evidence_views", []) if record.get("id")
    ]
    if config.get("state_tracking"):
        state_tracking = compile_state_tracking(
            config["state_tracking"], config["parts"], config.get("joints", []), evidence_ids
        )
    else:
        state_tracking = {
            "schema_version": 1,
            "status": "not_configured",
            "observations": [],
            "moving_parts": [],
            "relations": [],
            "scope": "No raw RGB state packet was supplied for this structure plan",
        }
    proxies = world_proxies(config, base)
    if config.get("topology_source") == "structure_proxy":
        mesh, labels, input_visuals = prepare_proxy_visuals(config, base, proxies)
    else:
        mesh, labels, input_visuals = prepare_visuals(config, base, proxies)
    source_face_count = int(len(mesh.faces))
    ownership = _face_ownership_report(mesh, labels, config["parts"])
    if ownership["status"] != "passed":
        raise ValueError("WHOLE_MESH_FACE_OWNERSHIP_FAILED: source geometry was not losslessly assigned")
    # Apply host edits in each part's local frame before reassembling the
    # world-space surface.  This is required for an opening or cavity to be
    # present in both the assembled GLB and the individual part exports.
    edited_world, edited_labels = [], []
    for index, part in enumerate(config["parts"]):
        local = mesh.submesh([np.flatnonzero(labels == index)], append=True)
        local.apply_transform(np.linalg.inv(matrix(part["rest_transform"])))
        local = apply_feature_operations(
            local,
            [feature for feature in config.get("features", []) if feature["part"] == part["name"]],
        )
        local.apply_transform(matrix(part["rest_transform"]))
        edited_world.append(local)
        edited_labels.append(np.full(len(local.faces), index, dtype=np.int32))
    if edited_world:
        mesh = trimesh.util.concatenate(edited_world)
        labels = np.concatenate(edited_labels)
    # Visual surfaces are reconstructed by SAM3D.  Parametric interaction
    # features are added in the owning part's local frame, then transformed to
    # the assembled asset frame.  This keeps the feature compiler independent
    # of any object-specific script.
    assign_rotary_controls(config, feature_compilation, proxies)
    feature_world, feature_labels = [], []
    part_indices = {part["name"]: index for index, part in enumerate(config["parts"])}
    for part in config["parts"]:
        for feature in feature_compilation.meshes[part["name"]]:
            generated = feature.copy()
            generated.apply_transform(matrix(part["rest_transform"]))
            feature_world.append(generated)
            feature_labels.append(np.full(len(generated.faces), part_indices[part["name"]], dtype=np.int32))
    if feature_world:
        mesh = trimesh.util.concatenate([mesh, *feature_world])
        labels = np.concatenate([labels, *feature_labels])
    generated_quality = {"status": "not_configured"}
    simplified_quality = {"status": "not_configured"}
    if any(part.get("geometry_quality") for part in config["parts"]):
        from hybrid_geometry_quality import enforce
        quality_surfaces = None
        if proxies:
            quality_surfaces = {
                part["name"]: trimesh.util.concatenate([item.copy() for item in proxies[part["name"]]])
                for part in config["parts"]
            }
        generated_quality = enforce(config, base, output, surfaces=quality_surfaces)
        simplified_quality = enforce(
            config,
            base,
            output,
            surfaces={
                part["name"]: mesh.submesh([np.flatnonzero(labels == i)], append=True)
                for i, part in enumerate(config["parts"])
            },
            stage="after_simplification",
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        work = Path(temporary) / "structure"
        (work / "parts").mkdir(parents=True)
        source_path = Path(str(config.get("source_mesh", "")))
        if not source_path.is_absolute():
            source_path = (base / source_path).resolve()
        appearance_surface = None
        asset_to_source = None
        source_has_texture = False
        if source_path.is_file():
            shutil.copyfile(source_path, work / "whole_source.glb")
            source_scene = trimesh.load(source_path, force="scene", process=False)
            source_meshes = source_scene.dump()
            source_has_texture = any(mesh.visual.kind == "texture" for mesh in source_meshes)
            appearance_surface = SourceSurface(source_meshes)
            asset_to_source = np.linalg.inv(matrix(config.get("source_to_asset", np.eye(4).tolist())))
        mesh.export(work / "structured_surface.glb")
        feature_plan = feature_compilation.plan()
        for feature in feature_plan["features"]:
            directory = work / "features" / feature["id"]
            directory.mkdir(parents=True)
            feature_mesh = feature_compilation.fragments[feature["id"]]
            feature_mesh.export(directory / "mesh.obj")
            feature["mesh"] = f"features/{feature['id']}/mesh.obj"
        part_records = []
        part_geometry = []
        for index, part in enumerate(config["parts"]):
            name = part["name"]
            visual = mesh.submesh([np.flatnonzero(labels == index)], append=True)
            visual.apply_transform(np.linalg.inv(matrix(part["rest_transform"])))
            part_features = [feature for feature in feature_compilation.features if feature["part"] == name]
            visual = apply_feature_operations(visual, part_features)
            directory = work / "parts" / name
            directory.mkdir(parents=True)
            appearance_vertices = None
            if appearance_surface is not None:
                asset_vertices = trimesh.transform_points(visual.vertices, matrix(part["rest_transform"]))
                appearance_vertices = trimesh.transform_points(asset_vertices, asset_to_source)
            export = export_surface(visual, directory, appearance_surface, appearance_vertices)
            part_geometry.append({
                "part": name,
                "watertight": bool(visual.is_watertight),
                "finite_geometry": bool(np.isfinite(visual.vertices).all()),
                "faces": int(len(visual.faces)),
            })
            part_records.append({
                "name": name,
                "rest_transform": part["rest_transform"],
                "evidence": part["evidence"],
                "features": [feature["id"] for feature in feature_compilation.features if feature["part"] == name],
                "visual": f"parts/{name}/mesh.obj",
                "texture": f"parts/{name}/mesh.png",
                **export,
                "source_faces": int(np.count_nonzero(labels == index)),
            })
        feature_detail = _feature_detail_report(
            feature_compilation.features,
            [part["name"] for part in config["parts"]],
            labels,
            source_face_count,
        )
        texture_manifest = {
            "source": "whole_source.glb" if (work / "whole_source.glb").is_file() else "structured_surface.glb",
            "whole_texture_preserved": bool(source_has_texture),
            "texture_source": "original_whole_surface_projection",
            "source_material_kind": "texture" if source_has_texture else "vertex_color",
            "parts": [
                {
                    "name": record["name"],
                    "obj": record["visual"],
                    "mtl": record["visual"].replace(".obj", ".obj.mtl"),
                    "png": record["texture"],
                    "ply": record["visual"].replace(".obj", ".ply"),
                    "texture_size": record["texture_size"],
                }
                for record in part_records
            ],
            "status": "passed" if all(Path(work / record["texture"]).is_file() for record in part_records) else "failed",
        }
        appearance_quality = {
            "status": "source_texture_projected" if source_has_texture else "vertex_color_baked",
            "raw_rgb_projection": False,
            "source_material_kind": texture_manifest["source_material_kind"],
            "note": "Part textures are projected from the aligned whole SAM3D surface; raw RGB texture projection requires calibrated view textures." if not source_has_texture else "Part textures are projected from the aligned whole SAM3D surface texture.",
        }
        feature_plan["part_geometry"] = part_geometry
        feature_plan["overall_status"] = (
            "passed"
            if all(check["status"] == "passed" for check in feature_plan["checks"])
            and all(item["watertight"] and item["finite_geometry"] for item in part_geometry)
            and not any(feature.get("requires_boolean_host") for feature in feature_plan["features"])
            else "needs_review"
        )
        write_json(work / "feature_plan.json", feature_plan)
        write_json(work / "face_ownership_report.json", ownership)
        write_json(work / "feature_detail_report.json", feature_detail)
        write_json(work / "state_tracking.json", state_tracking)
        write_json(work / "texture_manifest.json", texture_manifest)
        joints = _relative_joints(config)
        state_by_joint = {
            relation["name"]: relation
            for relation in state_tracking.get("relations", [])
            if relation.get("name")
        }
        for joint in joints:
            relation = state_by_joint.get(joint.get("name"))
            if relation:
                joint["evidence"] = relation.get("evidence_frames", [])
            if "limits" not in joint and "lower" in joint and "upper" in joint:
                joint["limits"] = [joint["lower"], joint["upper"]]
        from interaction_contract import _promote_feature_relations
        knobs = [f for f in feature_plan["features"] if f["kind"] == "knob"]
        joints = _promote_feature_relations({**config, "features": knobs}, joints)
        plan = {
            "schema_version": 1,
            "mode": "structure_only",
            "physics_pending": True,
            "physics_estimator": "usdcraft",
            "name": config.get("name", output.name),
            "base_mode": config.get("base_mode", "fixed"),
            "root": config["root"],
            "source_config": str(config_path),
            "source_config_sha256": digest(config_path),
            "source_hdf5": config.get("source_hdf5"),
            "assembled_visual": "structured_surface.glb",
            "whole_source_visual": "whole_source.glb" if (work / "whole_source.glb").is_file() else None,
            "appearance_mode": appearance_mode(config),
            "partition_method": "closed_structural_topology_with_whole_surface_appearance" if config.get("topology_source") == "structure_proxy" else ("whole_mesh_triangle_ownership" if appearance_mode(config) == "whole" else "explicit_per_part_sources"),
            "source_face_count": source_face_count,
            "face_ownership_report": "face_ownership_report.json",
            "feature_detail_report": "feature_detail_report.json",
            "state_tracking_report": "state_tracking.json",
            "texture_manifest": "texture_manifest.json",
            "appearance_quality": appearance_quality,
            "parts": part_records,
            "collision_policy": "exact_visual_geometry",
            "joints": joints,
            "features": feature_plan["features"],
            "feature_geometry_in_source": True,
            "feature_relations": feature_plan["relations"],
            "feature_checks": feature_plan["checks"],
            "feature_warnings": feature_plan["warnings"],
            "feature_status": feature_plan["overall_status"],
            "feature_detail_status": feature_detail["status"],
            "feature_part_geometry": feature_plan["part_geometry"],
            "input_visuals": input_visuals,
            "reconstruction": reconstruction,
            "assembly_geometry": assembly_geometry,
            "assembly_relations": config.get("assembly_relations", []),
            "geometry_quality": {"generated": generated_quality, "simplified": simplified_quality},
            "notes": "Visual geometry and structural relations are authoritative. Estimate physical properties in the downstream USDCraft stage.",
        }
        assembled_scene = assemble_structural_scene(config, base, work, source_path) if (
            config.get("structure_mesh") and source_path.is_file()
        ) else None
        if assembled_scene is not None:
            plan["assembled_visual"] = assembled_scene.name
        plan["topology_source"] = config.get("topology_source", "whole_mesh_partition")
        plan["appearance_source"] = "whole_sam3d_surface"
        plan["source_hdf5"] = config.get("source_hdf5")
        plan["state_tracking"] = state_tracking
        write_json(work / "structure_plan.json", plan)
        write_json(work / "manifest.json", {
            "status": "structure_ready",
            "mode": "structure_only",
            "physics_pending": True,
            "appearance_mode": appearance_mode(config),
            "appearance_source": "whole_sam3d_surface",
            "topology_source": config.get("topology_source", "whole_mesh_partition"),
            "assembled_visual": plan["assembled_visual"],
            "whole_source_preserved": bool((work / "whole_source.glb").is_file()),
            "face_ownership_status": ownership["status"],
            "texture_status": texture_manifest["status"],
            "appearance_quality_status": appearance_quality["status"],
            "source_config": str(config_path),
            "source_config_sha256": digest(config_path),
            "part_count": len(part_records),
            "joint_count": len(joints),
            "assembly_geometry_status": assembly_geometry.get("status"),
        })
        work.rename(output)
    if original.get("thread_compile", True):
        compile_required_operators(
            output / "structure_plan.json",
            output_dir=output,
            feature_plan=output / "feature_plan.json",
            source_hdf5=plan.get("source_hdf5"),
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    _validate_structure_config(config)
    if args.plan:
        base = args.config.resolve().parent
        _, evidence = resolve_sources(config, base, (args.output or base / config["output"]).resolve(), plan=True)
        print(json.dumps({"mode": "structure_only", "config": config, "multiview_plan": evidence}, ensure_ascii=False, indent=2))
    else:
        print(build(args.config, args.output), flush=True)


if __name__ == "__main__":
    main()
