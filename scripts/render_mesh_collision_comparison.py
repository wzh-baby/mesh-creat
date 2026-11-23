#!/usr/bin/env python3
"""Render a lightweight CPU comparison of visual and collision geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def _downsample(mesh, limit):
    if len(mesh.faces) <= limit:
        return mesh
    try:
        import open3d as o3d

        simplified = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
            o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
        )
        if mesh.visual.kind == "vertex" and len(mesh.visual.vertex_colors) == len(mesh.vertices):
            simplified.vertex_colors = o3d.utility.Vector3dVector(
                np.asarray(mesh.visual.vertex_colors[:, :3], dtype=np.float64) / 255.0
            )
        simplified = simplified.simplify_quadric_decimation(target_number_of_triangles=limit)
        result = trimesh.Trimesh(
            np.asarray(simplified.vertices), np.asarray(simplified.triangles), process=False
        )
        if len(simplified.vertex_colors) == len(simplified.vertices):
            result.visual.vertex_colors = np.c_[
                np.asarray(simplified.vertex_colors) * 255.0,
                np.full(len(simplified.vertices), 255.0),
            ].astype(np.uint8)
        return result
    except Exception:
        indices = np.linspace(0, len(mesh.faces) - 1, limit, dtype=np.int64)
        return mesh.submesh([indices], append=True, repair=False)


def _world_meshes(scene, max_faces):
    result = {"carcass": [], "door": []}
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph.get(node, frame_from="world")
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(transform)
        group = "door" if node in {"door_panel", "door_handle"} else "carcass"
        result[group].append(_downsample(mesh, max_faces // 2))
    return result, scene.graph.get("door_hinge", frame_from="world")[0][:3, 3]


def _collision_meshes(asset_dir, plan, max_faces):
    result = {"carcass": [], "door": []}
    for part in plan["parts"]:
        source = asset_dir / "collision" / "parts" / part["name"] / "collision.obj"
        mesh = trimesh.load(source, force="mesh", process=False)
        mesh.apply_transform(np.asarray(part["rest_transform"], dtype=float))
        result[part["name"]].append(_downsample(mesh, max_faces))
    door_transform = np.asarray(next(p for p in plan["parts"] if p["name"] == "door")["rest_transform"], dtype=float)
    pivot = door_transform[:3, 3]
    return result, pivot


def _rotate_group(groups, pivot, axis, angle):
    rotation = trimesh.transformations.rotation_matrix(angle, axis, point=pivot)
    rotated = {name: [] for name in groups}
    for name, meshes in groups.items():
        for mesh in meshes:
            item = mesh.copy()
            if name == "door":
                item.apply_transform(rotation)
            rotated[name].append(item)
    return rotated


def _face_colors(mesh, fallback):
    if mesh.visual.kind == "vertex" and len(mesh.visual.vertex_colors) == len(mesh.vertices):
        return np.asarray(mesh.visual.vertex_colors[:, :3], dtype=np.float32)[mesh.faces].mean(axis=1) / 255.0
    return np.tile(np.asarray(fallback, dtype=float), (len(mesh.faces), 1))


def _draw(ax, groups, title, collision=False, max_extent=None):
    palette = ([0.52, 0.34, 0.16] if not collision else [0.9, 0.12, 0.08])
    all_vertices = []
    for name, meshes in groups.items():
        for mesh in meshes:
            all_vertices.append(mesh.vertices)
            mesh = _downsample(mesh, 7000)
            polygons = mesh.vertices[mesh.faces]
            colours = np.tile(np.asarray(palette, dtype=float), (len(mesh.faces), 1))
            collection = Poly3DCollection(
                polygons,
                facecolors=colours,
                edgecolors=(0.55, 0.03, 0.02, 0.45) if collision else (0.18, 0.10, 0.04, 0.35),
                linewidths=0.15 if collision else 0.10,
                alpha=0.24 if collision else 0.62,
            )
            ax.add_collection3d(collection)
    vertices = np.vstack(all_vertices)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0
    extent = float(np.max(vertices.max(axis=0) - vertices.min(axis=0))) if max_extent is None else max_extent
    half = extent * 0.55
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-62)
    ax.set_axis_off()
    ax.set_title(title, fontsize=13, pad=8)


def render(asset_dir, output, angle_deg=110.0, max_faces=24000):
    asset_dir = Path(asset_dir).resolve()
    plan = json.loads((asset_dir / "structure_plan.json").read_text())
    visual_scene = trimesh.load_scene(asset_dir / "assembled_structure.glb", process=False)
    visual, visual_pivot = _world_meshes(visual_scene, max_faces)
    collision, collision_pivot = _collision_meshes(asset_dir, plan, max_faces)
    axis = np.asarray(next(j for j in plan["joints"] if j["name"] == "door_hinge")["axis"], dtype=float)
    visual_open = _rotate_group(visual, visual_pivot, axis, np.deg2rad(angle_deg))
    collision_open = _rotate_group(collision, collision_pivot, axis, np.deg2rad(angle_deg))
    figure = plt.figure(figsize=(14, 10), dpi=120)
    rows = [
        (visual, "Visual mesh · closed", False),
        (collision, "Collision geometry · closed", True),
        (visual_open, f"Visual mesh · door {angle_deg:g}°", False),
        (collision_open, f"Collision geometry · door {angle_deg:g}°", True),
    ]
    all_vertices = np.vstack([mesh.vertices for groups in (visual, collision) for meshes in groups.values() for mesh in meshes])
    extent = float(np.max(all_vertices.max(axis=0) - all_vertices.min(axis=0)))
    for index, (groups, title, is_collision) in enumerate(rows, start=1):
        ax = figure.add_subplot(2, 2, index, projection="3d")
        _draw(ax, groups, title, is_collision, extent)
    figure.suptitle("Cabinet visual mesh and geometry-aligned collision body", fontsize=16)
    figure.tight_layout()
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("asset_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--angle-deg", type=float, default=110.0)
    args = parser.parse_args()
    print(render(args.asset_dir, args.output, args.angle_deg))


if __name__ == "__main__":
    main()
