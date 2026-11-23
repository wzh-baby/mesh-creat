#!/usr/bin/env python3
"""Run the shared structural operators on the switch, scanner, and drawer.

The visual meshes are the already reconstructed structured assets.  This
regression harness only partitions those meshes into moving and fixed parts,
compiles exact geometry-aligned collision meshes, and runs the common
interaction contract plus MuJoCo motion gate.  It never estimates physics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import trimesh

from compile_interaction import compile_interaction
from geometry_feature_compiler import compile_features


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw-data"
DEFAULT_OUTPUT = ROOT / "outputs" / "structure-operator-regression-20261120"


def translation(xyz):
    matrix = np.eye(4)
    matrix[:3, 3] = np.asarray(xyz, dtype=float)
    return matrix.tolist()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local_group(scene, nodes):
    meshes = []
    for node in nodes:
        _, key = scene.graph.get(node, frame_from="world")
        meshes.append(scene.geometry[key].copy())
    if not meshes:
        raise ValueError(f"No geometry nodes selected: {nodes}")
    result = trimesh.util.concatenate(meshes)
    result.remove_unreferenced_vertices()
    return result


def scene_groups(path):
    scene = trimesh.load_scene(path, process=False)
    by_parent = {}
    for node in scene.graph.nodes_geometry:
        parent = scene.graph.transforms.parents[node]
        by_parent.setdefault(parent, []).append(node)
    return scene, by_parent


def write_mesh(mesh, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path)
    return str(path.relative_to(path.parents[1]))


def raw_metadata(path):
    with h5py.File(path, "r") as handle:
        image = handle["dataset/observation/image"]
        streams = {}
        for name in image:
            group = image[name]
            timestamp = group.get("timestamp")
            if timestamp is not None:
                streams[name] = int(len(timestamp))
        return {"sha256": digest(path), "rgb_streams": streams}


def switch_case(root):
    source = ROOT / "outputs/dual-rocker-switch-structured/交付/白色双联翘板开关.glb"
    raw = RAW / "episode_92_131014_57_120121_glove.hdf5"
    scene, by_parent = scene_groups(source)
    fixed = local_group(scene, by_parent.get("world", []))
    left = local_group(scene, by_parent["left_rocker"])
    right = local_group(scene, by_parent["right_rocker"])
    left_pivot = [-0.01735, -0.00097, 0.00094]
    right_pivot = [0.01773, -0.00097, 0.00094]
    paths = {
        "switch_base": write_mesh(fixed, root / "parts/switch_base.obj"),
        "left_rocker": write_mesh(left, root / "parts/left_rocker.obj"),
        "right_rocker": write_mesh(right, root / "parts/right_rocker.obj"),
    }
    features = [
        {"id": "left_rocker_operator", "kind": "rocker", "part": "left_rocker", "mate_part": "switch_base",
         "motion_type": "revolute", "axis": [1, 0, 0], "origin": left_pivot, "limits": [-0.104719755, 0.104719755],
         "radius_m": 0.020, "height_m": 0.006, "confidence": 1.0, "evidence": ["RGB switch face and independent key geometry"]},
        {"id": "right_rocker_operator", "kind": "rocker", "part": "right_rocker", "mate_part": "switch_base",
         "motion_type": "revolute", "axis": [1, 0, 0], "origin": right_pivot, "limits": [-0.104719755, 0.104719755],
         "radius_m": 0.020, "height_m": 0.006, "confidence": 1.0, "evidence": ["RGB switch face and independent key geometry"]},
    ]
    plan = {
        "schema_version": 1, "mode": "structure_only", "name": "episode92_switch_operator",
        "root": "switch_base", "source_hdf5": str(raw.resolve()),
        "source_mesh": str(source.resolve()), "collision_policy": "exact_visual_geometry",
        "parts": [
            {"name": "switch_base", "visual": paths["switch_base"], "rest_transform": translation([0, 0, 0]), "evidence": [str(raw.resolve())]},
            {"name": "left_rocker", "visual": paths["left_rocker"], "rest_transform": translation(left_pivot), "evidence": [str(raw.resolve())]},
            {"name": "right_rocker", "visual": paths["right_rocker"], "rest_transform": translation(right_pivot), "evidence": [str(raw.resolve())]},
        ],
        "joints": [
            {"name": "left_rocker_joint", "parent": "switch_base", "child": "left_rocker", "type": "revolute", "axis": [1, 0, 0], "origin": left_pivot, "limits": [-0.104719755, 0.104719755], "evidence": [str(raw.resolve())], "operator": "rocker"},
            {"name": "right_rocker_joint", "parent": "switch_base", "child": "right_rocker", "type": "revolute", "axis": [1, 0, 0], "origin": right_pivot, "limits": [-0.104719755, 0.104719755], "evidence": [str(raw.resolve())], "operator": "rocker"},
        ],
        "features": features,
        "operator": {"kind": "rocker", "source": str(raw.resolve()), "state_observation": "two independent pressable keys"},
    }
    return plan, raw, source


def scanner_case(root):
    source = ROOT / "outputs/barcode-scanner-100131-structured/交付/扫码枪_蓝色扳机.glb"
    raw = RAW / "episode_10_065730_91_110078_glove.hdf5"
    scene, by_parent = scene_groups(source)
    fixed = local_group(scene, by_parent.get("world", []))
    trigger = local_group(scene, by_parent["trigger_pivot"])
    pivot = [0.0, 0.02935, -0.00430]
    paths = {
        "scanner_body": write_mesh(fixed, root / "parts/scanner_body.obj"),
        "trigger": write_mesh(trigger, root / "parts/trigger.obj"),
    }
    feature = {"id": "trigger_operator", "kind": "button", "part": "trigger", "mate_part": "scanner_body",
               "motion_type": "revolute", "axis": [1, 0, 0], "origin": pivot, "limits": [0.0, 0.157079633],
               "radius_m": 0.012, "height_m": 0.020, "confidence": 1.0,
               "evidence": ["RGB blue trigger and pressure animation"]}
    plan = {
        "schema_version": 1, "mode": "structure_only", "name": "episode10_scanner_operator",
        "root": "scanner_body", "source_hdf5": str(raw.resolve()),
        "source_mesh": str(source.resolve()), "collision_policy": "exact_visual_geometry",
        "parts": [
            {"name": "scanner_body", "visual": paths["scanner_body"], "rest_transform": translation([0, 0, 0]), "evidence": [str(raw.resolve())]},
            {"name": "trigger", "visual": paths["trigger"], "rest_transform": translation(pivot), "evidence": [str(raw.resolve())]},
        ],
        "joints": [{"name": "trigger_joint", "parent": "scanner_body", "child": "trigger", "type": "revolute", "axis": [1, 0, 0], "origin": pivot, "limits": [0.0, 0.157079633], "evidence": [str(raw.resolve())], "operator": "button"}],
        "features": [feature],
        "operator": {"kind": "button", "motion_type": "revolute", "source": str(raw.resolve()), "state_observation": "pressable blue trigger"},
    }
    return plan, raw, source


def drawer_case(root):
    source = ROOT / "outputs/episode-397-reconstruction/交付/双层桌面收纳柜.glb"
    raw = RAW / "episode_397_221341_130_110115_glove.hdf5"
    scene, by_parent = scene_groups(source)
    fixed = local_group(scene, by_parent.get("world", []))
    lower = local_group(scene, by_parent["lower_drawer"])
    lower_transform = scene.graph.get("lower_drawer", frame_from="world")[0]
    lower.apply_transform(lower_transform)
    fixed = trimesh.util.concatenate((fixed, lower))
    drawer = local_group(scene, by_parent["upper_drawer"])
    # The existing calibrated structured asset uses this rest frame.  The
    # fitted RGBD motion is a 170.736 mm slide along the depth axis.
    anchor = [0.0, 0.19804070065131156, -0.09848612552267618]
    travel = 0.1707362544662382
    paths = {
        "cabinet": write_mesh(fixed, root / "parts/cabinet.obj"),
        "drawer": write_mesh(drawer, root / "parts/drawer.obj"),
    }
    feature = {"id": "drawer_slide_operator", "kind": "slider", "part": "drawer", "mate_part": "cabinet",
               "axis": [0, 0, 1], "origin": anchor, "travel_m": travel, "length_m": travel,
               "width_m": 0.006, "height_m": 0.006, "confidence": 1.0,
               "evidence": [str(raw.resolve()), "RGBD frame 12 closed and frame 450 open"]}
    plan = {
        "schema_version": 1, "mode": "structure_only", "name": "episode397_drawer_operator",
        "root": "cabinet", "source_hdf5": str(raw.resolve()),
        "source_mesh": str(source.resolve()), "collision_policy": "exact_visual_geometry",
        "parts": [
            {"name": "cabinet", "visual": paths["cabinet"], "rest_transform": translation([0, 0, 0]), "evidence": [str(raw.resolve())]},
            {"name": "drawer", "visual": paths["drawer"], "rest_transform": translation(anchor), "evidence": [str(raw.resolve()), "RGBD frame 12 closed and frame 450 open"]},
        ],
        "joints": [{"name": "drawer_slide_joint", "parent": "cabinet", "child": "drawer", "type": "prismatic", "axis": [0, 0, 1], "origin": anchor, "limits": [0.0, travel], "evidence": [str(raw.resolve()), "RGBD frame 12 closed and frame 450 open"], "operator": "slider"}],
        "features": [feature],
        "operator": {"kind": "slider", "source": str(raw.resolve()), "state_observation": "upper drawer closed/open states"},
        "source_partition": {
            "fixed_groups": ["world", "lower_drawer"],
            "moving_groups": ["upper_drawer"],
            "source_geometry_nodes": 23,
            "covered_geometry_nodes": len(by_parent.get("world", [])) + len(by_parent.get("lower_drawer", [])) + len(by_parent.get("upper_drawer", [])),
        },
    }
    return plan, raw, source


def run_case(name, builder, output_root):
    case_dir = output_root / name
    case_dir.mkdir(parents=True)
    plan, raw, source = builder(case_dir)
    plan_path = case_dir / "structure_plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    feature_compilation = compile_features(plan["features"], [part["name"] for part in plan["parts"]])
    (case_dir / "operator_feature_plan.json").write_text(json.dumps(feature_compilation.plan(), ensure_ascii=False, indent=2) + "\n")
    metadata = raw_metadata(raw)
    interaction_dir = case_dir / "interaction"
    _, ready = compile_interaction(plan_path, interaction_dir, mujoco_python=Path(sys.executable), steps=900)
    interaction = json.loads((interaction_dir / "interaction_validation.json").read_text())
    result = {
        "name": name,
        "status": "passed" if ready else "failed",
        "operator": plan["operator"],
        "raw_hdf5": str(raw.resolve()),
        "raw_metadata": metadata,
        "source_mesh": str(source.resolve()),
        "structure_plan": str(plan_path.resolve()),
        "operator_feature_plan": str((case_dir / "operator_feature_plan.json").resolve()),
        "interaction_manifest": str((interaction_dir / "manifest.json").resolve()),
        "interaction_validation": interaction,
    }
    (case_dir / "validation_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    results = [
        run_case("episode92_switch", switch_case, output),
        run_case("episode10_scanner", scanner_case, output),
        run_case("episode397_drawer", drawer_case, output),
    ]
    summary = {"status": "passed" if all(item["status"] == "passed" for item in results) else "failed", "cases": results}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": summary["status"], "cases": [(r["name"], r["status"]) for r in results]}, ensure_ascii=False, indent=2))
    if summary["status"] != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
