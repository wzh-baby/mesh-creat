#!/usr/bin/env python3
"""Validate the first whole-surface cabinet structure handoff."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from interaction_contract import InteractionContractError, load_and_normalize


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def closed_components(mesh):
    components = mesh.split(only_watertight=False) if len(mesh.faces) else []
    return bool(components) and all(component.is_watertight for component in components)


def validate(output: Path) -> dict:
    manifest = json.loads((output / "manifest.json").read_text())
    plan = json.loads((output / "structure_plan.json").read_text())
    errors = []
    checks = {}

    checks["structure_ready"] = manifest.get("status") == "structure_ready"
    checks["physics_pending"] = bool(manifest.get("physics_pending")) and bool(plan.get("physics_pending"))
    checks["whole_source_preserved"] = bool(manifest.get("whole_source_preserved")) and (output / "whole_source.glb").is_file()
    checks["raw_hdf5_recorded"] = bool(plan.get("source_hdf5")) and Path(plan["source_hdf5"]).is_file()
    checks["state_tracking_recorded"] = len(plan.get("state_tracking", {}).get("observations", [])) >= 2
    tracking_path = output / "state_tracking.json"
    checks["state_tracking_compiled"] = tracking_path.is_file() and json.loads(tracking_path.read_text()).get("status") == "passed"
    checks["quality_gate_passed"] = plan.get("geometry_quality", {}).get("generated", {}).get("status") == "passed"
    checks["appearance_source_is_whole"] = plan.get("appearance_source") == "whole_sam3d_surface"
    checks["topology_source_is_structural"] = plan.get("topology_source") == "structure_proxy"
    assembly_geometry = plan.get("assembly_geometry", {})
    checks["assembly_geometry_gate_passed"] = assembly_geometry.get("status") == "passed" and all(
        relation.get("status") == "passed" for relation in assembly_geometry.get("relations", [])
    )
    try:
        contract = load_and_normalize(output / "structure_plan.json")
        checks["interaction_contract_passed"] = contract.get("status") == "passed"
    except InteractionContractError:
        contract = None
        checks["interaction_contract_passed"] = False

    whole = trimesh.load_scene(output / "whole_source.glb", process=False).to_mesh()
    checks["whole_mesh_finite"] = bool(np.isfinite(whole.vertices).all())
    checks["whole_mesh_closed"] = bool(whole.is_watertight)

    assembled_path = output / "assembled_structure.glb"
    checks["assembled_scene_present"] = assembled_path.is_file()
    if assembled_path.is_file():
        scene = trimesh.load_scene(assembled_path, process=False)
        node_names = set(scene.graph.nodes)
        checks["hinge_node_present"] = "door_hinge" in node_names
        checks["door_panel_present"] = "door_panel" in node_names
        checks["door_handle_present"] = "door_handle" in node_names
        checks["door_parts_share_hinge"] = all(
            scene.graph.transforms.parents.get(name) == "door_hinge"
            for name in ("door_panel", "door_handle")
        )
        for name in ("door_panel", "door_handle"):
            key = scene.graph.get(name, frame_from="world")[1]
            geometry = scene.geometry[key]
            checks[f"{name}_finite"] = bool(np.isfinite(geometry.vertices).all())
            checks[f"{name}_closed"] = bool(geometry.is_watertight)
            checks[f"{name}_nonempty"] = bool(len(geometry.faces))

    quality_path = output.parent / (output.name + ".after_simplification.quality.json")
    if quality_path.is_file():
        quality = json.loads(quality_path.read_text())
        checks["export_quality_gate_passed"] = quality.get("status") == "passed" and not quality.get("blocks_assembly")
    else:
        checks["export_quality_gate_passed"] = False

    for name, passed in checks.items():
        if not passed:
            errors.append(name)
    return {
        "status": "passed" if not errors else "failed",
        "checks": checks,
        "errors": errors,
        "output": str(output.resolve()),
        "whole_source_sha256": sha256(output / "whole_source.glb") if (output / "whole_source.glb").is_file() else None,
        "assembled_source_sha256": sha256(assembled_path) if assembled_path.is_file() else None,
        "interaction_contract": contract,
        "scope": "Whole SAM3D appearance plus raw-RGB structural topology and hinge-node checks. Physics estimation remains pending.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate(args.output)
    destination = args.report or (args.output / "validation.json")
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(0 if report["status"] == "passed" else 2)


if __name__ == "__main__":
    main()
