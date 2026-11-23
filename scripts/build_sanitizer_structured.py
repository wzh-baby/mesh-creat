#!/usr/bin/env python3
"""Build a sanitizer with the explicit structured-assembly interface flow."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

def primary_surface(mesh):
    components = mesh.split(only_watertight=False)
    if not components:
        raise ValueError("Whole mesh has no connected surface")
    return max(components, key=lambda part: len(part.faces)), len(components)


def part_from_faces(mesh, ids):
    return mesh.submesh([np.asarray(ids, dtype=np.int64)], append=True, repair=False)


def clip_surface_by_y(mesh, threshold, keep_below):
    """Split a surface at the structural interface plane.

    Face-centroid ownership leaves triangles crossing the plane in one part,
    which makes the two parts overlap at the neck.  Clipping each triangle
    gives both parts the same measured interface without changing either
    part's appearance or its eventual collision geometry.
    """
    vertices = np.asarray(mesh.vertices, dtype=float)
    colors = np.asarray(mesh.visual.vertex_colors, dtype=np.uint8)
    output_vertices = []
    output_colors = []
    output_faces = []

    def inside(value):
        return value <= threshold + 1e-10 if keep_below else value >= threshold - 1e-10

    for face in np.asarray(mesh.faces, dtype=np.int64):
        polygon = [(vertices[index], colors[index]) for index in face]
        clipped = []
        for current, following in zip(polygon, polygon[1:] + polygon[:1]):
            current_inside = inside(current[0][1])
            following_inside = inside(following[0][1])
            if current_inside != following_inside:
                delta = following[0][1] - current[0][1]
                ratio = 0.0 if abs(delta) < 1e-12 else (threshold - current[0][1]) / delta
                point = current[0] + ratio * (following[0] - current[0])
                color = np.rint(current[1] + ratio * (following[1].astype(float) - current[1])).astype(np.uint8)
                clipped.append((point, color))
            if current_inside:
                clipped.append(current)
        if len(clipped) < 3:
            continue
        for index in range(1, len(clipped) - 1):
            triangle = [clipped[0], clipped[index], clipped[index + 1]]
            points = np.asarray([item[0] for item in triangle])
            if np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])) < 1e-12:
                continue
            start = len(output_vertices)
            output_vertices.extend(points)
            output_colors.extend(item[1] for item in triangle)
            output_faces.append([start, start + 1, start + 2])
    if not output_faces:
        raise ValueError("Interface clipping produced an empty structural part")
    result = trimesh.Trimesh(np.asarray(output_vertices), np.asarray(output_faces), process=False)
    result.visual.vertex_colors = np.asarray(output_colors, dtype=np.uint8)
    return result


def transform(mesh):
    mesh = mesh.copy()
    mesh.vertices = mesh.vertices * 0.20
    mesh.vertices[:, 1] += 0.10
    return mesh


def combine(*meshes):
    return trimesh.util.concatenate(list(meshes))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--whole", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interface-y", type=float, default=0.305)
    parser.add_argument("--pitch", type=float, default=0.004)
    parser.add_argument("--turns", type=float, default=4.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    loaded = trimesh.load(args.whole, force="mesh", process=False)
    whole, component_count = primary_surface(loaded)
    centers = whole.triangles_center
    pump_ids = np.flatnonzero(centers[:, 1] >= args.interface_y)
    body_ids = np.flatnonzero(centers[:, 1] < args.interface_y)
    if not len(body_ids) or not len(pump_ids):
        raise ValueError("Structured interface produced an empty part")
    if len(np.unique(np.concatenate([body_ids, pump_ids]))) != len(whole.faces):
        raise ValueError("Structured assembly dropped source triangles")

    body = transform(clip_surface_by_y(whole, args.interface_y, keep_below=True))
    pump = transform(clip_surface_by_y(whole, args.interface_y, keep_below=False))
    barrel = pump.vertices[(pump.vertices[:, 1] >= 0.165) & (pump.vertices[:, 1] <= 0.180)]
    if len(barrel) == 0:
        raise ValueError("Pump thread barrel is missing from the structured surface")
    axis_offset = barrel[:, [0, 2]].mean(axis=0)
    pump.vertices[:, [0, 2]] -= axis_offset
    barrel = pump.vertices[(pump.vertices[:, 1] >= 0.165) & (pump.vertices[:, 1] <= 0.180)]
    # Keep the observed source surface as the authoritative partition.  The
    # shared thread compiler adds a validated neck extension after this stage
    # when the source ends at the shoulder.
    body_visual = body
    pump_visual = pump

    interface_y_m = args.interface_y * 0.20 + 0.10
    # Collision geometry is the same surface that is delivered for rendering.
    # The screw relation supplies the rotation-to-lift constraint.  It does
    # not introduce a second, synthetic helix or a convex proxy that could
    # disagree with the reconstructed bottle and pump geometry.
    body_collision = body_visual.copy()
    pump_collision = pump_visual.copy()

    body_visual.export(args.output / "bottle_body.obj")
    pump_visual.export(args.output / "pump_cap.obj")
    body_collision.export(args.output / "bottle_body_collision.obj")
    pump_collision.export(args.output / "pump_cap_collision.obj")
    combine(body_visual, pump_visual).export(args.output / "sanitizer_parts.glb")

    plan = {
        "schema_version": 1,
        "mode": "structure_only",
        "physics_pending": True,
        "root": "bottle_body",
        "workflow": "structured_parametric_assembly_from_whole_surface",
        "source_whole_mesh": str(args.whole.resolve()),
        "source_connected_components": component_count,
        "assembled_visual": "sanitizer_parts.glb",
        "appearance_mode": "whole_surface_partition",
        "parts": [
            {"name": "bottle_body", "visual": "bottle_body.obj", "collision": "bottle_body_collision.obj", "rest_transform": np.eye(4).tolist(), "evidence": ["assembled frame"], "interface": "hollow_neck_collar"},
            {"name": "pump_cap", "visual": "pump_cap.obj", "collision": "pump_cap_collision.obj", "rest_transform": np.eye(4).tolist(), "evidence": ["detached frame"]},
        ],
        "interface": {"axis": [0, 1, 0], "canonical_y": args.interface_y, "asset_y_m": interface_y_m, "geometry": "cap_derived_neck", "geometry_adapter": "cap_derived_neck", "pump_thread_barrel_diameter_m": float(np.linalg.norm(barrel[:, [0, 2]], axis=1).max()) * 2.0, "pump_axis_offset_corrected_m": [float(axis_offset[0]), 0.0, float(axis_offset[1])]},
        "joints": [{
            "name": "pump_thread",
            "type": "screw",
            "parent": "bottle_body",
            "child": "pump_cap",
            "axis": [0, 1, 0],
            "origin": [0, interface_y_m, 0],
            "pitch_m": args.pitch,
            "evidence": ["detached RGB", "first-frame structural masks"],
            "interface": {
                "turns": args.turns,
                "geometry_adapter": "cap_derived_neck",
                "cap_wall_ratio": 0.33,
                "thread_root_margin_m": 0.0025,
                "ridge_height_m": min(0.0002, args.pitch * 0.05),
                "clearance_m": 0.0005,
                "engagement_height_m": args.pitch * args.turns,
            },
            "source": "detached RGB and first-frame structural masks",
        }],
        "collision_policy": "exact_visual_geometry",
        "physics_scope": "collision and joint geometry only; physical properties remain for USDCraft",
    }
    (args.output / "structure_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"body_faces": len(body_visual.faces), "pump_faces": len(pump_visual.faces), "output": str(args.output.resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
