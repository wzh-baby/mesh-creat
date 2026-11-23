#!/usr/bin/env python3
"""Assemble part-wise SAM3D meshes and compile a screw relation asset."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import trimesh


def helix_tube(radius, y0, pitch, turns, tube_radius, phase=0.0, steps=120, sides=8):
    points = []
    normals = []
    for i in range(steps + 1):
        t = 2.0 * math.pi * turns * i / steps + phase
        center = np.array([radius * math.cos(t), y0 + pitch * (t - phase) / (2.0 * math.pi), radius * math.sin(t)])
        radial = np.array([math.cos(t), 0.0, math.sin(t)])
        tangent = np.array([-radius * math.sin(t), pitch / (2.0 * math.pi), radius * math.cos(t)])
        tangent /= np.linalg.norm(tangent)
        binormal = np.cross(tangent, radial)
        binormal /= np.linalg.norm(binormal)
        for j in range(sides):
            a = 2.0 * math.pi * j / sides
            points.append(center + tube_radius * (math.cos(a) * radial + math.sin(a) * binormal))
    faces = []
    for i in range(steps):
        for j in range(sides):
            a = i * sides + j
            b = i * sides + (j + 1) % sides
            c = (i + 1) * sides + (j + 1) % sides
            d = (i + 1) * sides + j
            faces.extend([(a, b, c), (a, c, d)])
    return trimesh.Trimesh(np.asarray(points), np.asarray(faces), process=False)


def simplify(mesh, triangles=28000):
    if len(mesh.faces) <= triangles:
        return mesh
    try:
        import open3d as o3d

        raw = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(mesh.vertices),
            o3d.utility.Vector3iVector(mesh.faces),
        )
        raw = raw.simplify_quadric_decimation(triangles)
        return trimesh.Trimesh(np.asarray(raw.vertices), np.asarray(raw.triangles), process=False)
    except Exception:
        return mesh


def transform_body(mesh):
    mesh = mesh.copy()
    center = mesh.bounds.mean(0)
    mesh.vertices = (mesh.vertices - center) * 0.20 + np.array([0.0, 0.10, 0.0])
    return simplify(mesh)


def transform_pump(mesh):
    mesh = mesh.copy()
    center = mesh.bounds.mean(0)
    vertices = mesh.vertices - center
    # SAM3D's pump canonical long axis is Z. Rotate it onto the bottle Y axis.
    rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    mesh.vertices = vertices @ rot.T * 0.08 + np.array([0.0, 0.22, 0.0])
    return simplify(mesh)


def colored(mesh, color):
    mesh = mesh.copy()
    mesh.visual.vertex_colors = np.tile(np.asarray([*color, 255], dtype=np.uint8), (len(mesh.vertices), 1))
    return mesh


def combine(base, feature):
    return trimesh.util.concatenate([base, feature])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--pump", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pitch", type=float, default=0.004)
    parser.add_argument("--turns", type=float, default=4.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    body = transform_body(trimesh.load(args.body, force="mesh", process=False))
    pump = transform_pump(trimesh.load(args.pump, force="mesh", process=False))
    body_thread = helix_tube(0.027, 0.184, args.pitch, args.turns, 0.0015)
    pump_thread = helix_tube(0.030, 0.184, args.pitch, args.turns, 0.0014, phase=math.pi)
    body = combine(body, body_thread)
    pump = combine(pump, pump_thread)
    visual_body = colored(body, (225, 228, 230))
    visual_pump = colored(pump, (20, 35, 180))
    collision_body = body.copy()
    collision_pump = pump.copy()
    for mesh, name in [(visual_body, "bottle_body"), (visual_pump, "pump_cap")]:
        mesh.export(args.output / f"{name}.obj")
    collision_body.export(args.output / "bottle_body_collision.obj")
    collision_pump.export(args.output / "pump_cap_collision.obj")
    combined = trimesh.util.concatenate([visual_body, visual_pump])
    combined.export(args.output / "sanitizer_parts.glb")
    structure = {
        "schema_version": 1,
        "mode": "structure_only",
        "physics_pending": True,
        "root": "bottle_body",
        "workflow": "partwise_sam3d_geometry_compiler",
        "source_parts": {"body": str(args.body.resolve()), "pump_cap": str(args.pump.resolve())},
        "assembled_visual": "sanitizer_parts.glb",
        "appearance_mode": "per_part",
        "parts": [
            {"name": "bottle_body", "visual": "bottle_body.obj", "collision": "bottle_body_collision.obj", "rest_transform": np.eye(4).tolist(), "evidence": ["assembled frame"]},
            {"name": "pump_cap", "visual": "pump_cap.obj", "collision": "pump_cap_collision.obj", "rest_transform": np.eye(4).tolist(), "evidence": ["detached frame"]},
        ],
        "joints": [{
            "name": "pump_thread",
            "type": "screw",
            "parent": "bottle_body",
            "child": "pump_cap",
            "axis": [0, 1, 0],
            "pitch_m": args.pitch,
            "turns": args.turns,
            "evidence": ["task verb", "detached-pump structural RGB evidence"],
            "interface": {
                "turns": args.turns,
                "male_radius_m": 0.027,
                "female_radius_m": 0.030,
                "ridge_height_m": 0.0015,
                "clearance_m": 0.0005,
                "engagement_height_m": args.pitch * args.turns,
            },
            "source": "task verb and detached-pump structural RGB evidence",
        }],
        "collision_policy": "exact_visual_geometry",
    }
    (args.output / "structure_plan.json").write_text(json.dumps(structure, ensure_ascii=False, indent=2))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
