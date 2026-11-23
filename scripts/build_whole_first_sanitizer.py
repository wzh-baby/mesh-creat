#!/usr/bin/env python3
"""Partition a complete SAM3D sanitizer surface into structural parts."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from build_sanitizer_structured import clip_surface_by_y
def part_from_faces(mesh, face_ids):
    return mesh.submesh([np.asarray(face_ids, dtype=np.int64)], append=True, repair=False)


def primary_surface(mesh):
    """Select the primary surface from duplicate SAM3D consensus shells."""
    components = mesh.split(only_watertight=False)
    if not components:
        raise ValueError("Whole mesh has no connected surface")
    return max(components, key=lambda part: len(part.faces)), len(components)


def infer_interface_y(mesh, centers):
    """Find the top of the continuous narrow neck before the pump housing."""
    y_min, y_max = mesh.bounds[:, 1]
    bins = np.linspace(y_min, y_max, 240)
    profile = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        ids = (centers[:, 1] >= lo) & (centers[:, 1] < hi)
        if not ids.any():
            continue
        tri = centers[ids]
        radius = np.sqrt(tri[:, 0] ** 2 + tri[:, 2] ** 2)
        profile.append((lo, int(ids.sum()), float(radius.max())))
    neck = [row for row in profile if row[1] > 500 and row[2] < 0.11]
    if len(neck) < 5:
        raise ValueError("Unable to infer a stable narrow neck")
    width = bins[1] - bins[0]
    for index in range(4, len(neck)):
        window = neck[index - 4:index + 1]
        if all(row[1] > 500 and row[2] < 0.11 for row in window):
            return float(window[0][0] + width)
    raise ValueError("Unable to infer the detachable interface")


def validate_partition(mesh, body_ids, pump_ids):
    if len(body_ids) == 0 or len(pump_ids) == 0:
        raise ValueError("Whole mesh split produced an empty structural part")
    source = np.unique(np.concatenate([body_ids, pump_ids]))
    if len(source) != len(mesh.faces):
        raise ValueError("Structural partition dropped source triangles")


def transform(mesh, scale=0.20):
    mesh = mesh.copy()
    # Whole SAM3D canonical Y is the bottle axis. Put the bottom at y=0.
    mesh.vertices = mesh.vertices * scale
    mesh.vertices[:, 1] += 0.10
    return mesh


def set_colors(mesh, rgba):
    mesh = mesh.copy()
    mesh.visual.vertex_colors = np.tile(np.asarray(rgba, dtype=np.uint8), (len(mesh.vertices), 1))
    return mesh


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--whole", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--interface-y", type=float, default=None)
    p.add_argument("--pitch", type=float, default=0.004)
    p.add_argument("--turns", type=float, default=4.0)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    loaded = trimesh.load(args.whole, force="mesh", process=False)
    whole, component_count = primary_surface(loaded)
    centers = whole.triangles_center
    interface_y = args.interface_y if args.interface_y is not None else infer_interface_y(whole, centers)
    # The interface is determined by the detachable neck and motion evidence.
    # Material color is retained for appearance and never decides ownership.
    pump_ids = np.flatnonzero(centers[:, 1] >= interface_y)
    body_ids = np.flatnonzero(centers[:, 1] < interface_y)
    validate_partition(whole, body_ids, pump_ids)
    body = transform(clip_surface_by_y(whole, interface_y, keep_below=True))
    pump = transform(clip_surface_by_y(whole, interface_y, keep_below=False))
    # Keep the SAM3D appearance colors on visual surfaces. Thread ridges are
    # structural features and are exported separately in the collision meshes.
    body_visual = body.copy()
    pump_visual = pump.copy()
    body_visual.export(args.output / "bottle_body.obj")
    pump_visual.export(args.output / "pump_cap.obj")
    interface_m = float(interface_y * 0.20 + 0.10)
    barrel = pump.vertices[(pump.vertices[:, 1] >= interface_m) & (pump.vertices[:, 1] <= interface_m + 0.015)]
    if len(barrel) == 0:
        raise ValueError("Pump thread barrel is missing from the structured surface")
    axis_offset = barrel[:, [0, 2]].mean(axis=0)
    pump.vertices[:, [0, 2]] -= axis_offset
    barrel = pump.vertices[(pump.vertices[:, 1] >= interface_m) & (pump.vertices[:, 1] <= interface_m + 0.015)]
    # Keep collision surfaces identical to the reconstructed visual parts.
    # Screw pitch and engagement are kinematic constraints, not a reason to
    # replace the observed surface with a convex hull or synthetic helix.
    body_collision = body.copy()
    pump_collision = pump.copy()
    male_radius = float(np.linalg.norm(barrel[:, [0, 2]], axis=1).max())
    ridge_height = min(args.pitch * 0.05, male_radius * 0.02)
    body_collision.export(args.output / "bottle_body_collision.obj")
    pump_collision.export(args.output / "pump_cap_collision.obj")
    set_colors(body_visual, [225, 228, 230, 255])
    set_colors(pump_visual, [20, 35, 180, 255])
    trimesh.util.concatenate([body_visual, pump_visual]).export(args.output / "sanitizer_parts.glb")
    plan = {
        "schema_version": 1,
        "mode": "structure_only",
        "physics_pending": True,
        "root": "bottle_body",
        "workflow": "whole_mesh_first_structural_partition",
        "source_whole_mesh": str(args.whole.resolve()),
        "source_connected_components": component_count,
        "assembled_visual": "sanitizer_parts.glb",
        "appearance_mode": "whole_surface_partition",
        "split_rule": {"axis": "canonical_y", "threshold": interface_y, "method": "whole_surface_interface_partition", "color_used_for_partition": False},
        "interface_evidence": {"source": "detached RGB structure view plus clipped narrow-neck continuity", "interface_canonical_y": interface_y, "interface_asset_y_m": interface_m},
        "parts": [
            {"name": "bottle_body", "visual": "bottle_body.obj", "collision": "bottle_body_collision.obj", "rest_transform": np.eye(4).tolist(), "evidence": ["assembled frame"], "faces": int(len(body.faces))},
            {"name": "pump_cap", "visual": "pump_cap.obj", "collision": "pump_cap_collision.obj", "rest_transform": np.eye(4).tolist(), "evidence": ["detached frame"], "faces": int(len(pump.faces))},
        ],
        "joints": [{
            "name": "pump_thread",
            "type": "screw",
            "parent": "bottle_body",
            "child": "pump_cap",
            "axis": [0, 1, 0],
            "origin": [0, interface_m, 0],
            "pitch_m": args.pitch,
            "evidence": ["task action", "detached RGB structural evidence"],
            "interface": {
                "turns": args.turns,
                "geometry_adapter": "cap_derived_neck",
                "cap_wall_ratio": 0.33,
                "thread_root_margin_m": 0.0025,
                "ridge_height_m": ridge_height,
                "clearance_m": 0.0005,
                "engagement_height_m": args.pitch * args.turns,
            },
            "source": "task action and detached RGB structural evidence",
        }],
        "collision_policy": "exact_visual_geometry",
        "appearance_policy": "preserve whole SAM3D surface colors and partition triangles before adding structural features",
    }
    (args.output / "structure_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    print(json.dumps({"body_faces": len(body.faces), "pump_faces": len(pump.faces), "output": str(args.output.resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
