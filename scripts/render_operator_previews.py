#!/usr/bin/env python3
"""Render color mesh and exact collision wireframe previews for operator cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection


def load_case(case_dir):
    plan = json.loads((case_dir / "structure_plan.json").read_text())
    parts = []
    for part in plan["parts"]:
        visual = trimesh.load(case_dir / part["visual"], force="mesh", process=False)
        collision = trimesh.load(case_dir / "interaction" / "collision" / "parts" / part["name"] / "collision.obj", force="mesh", process=False)
        transform = np.asarray(part.get("rest_transform", np.eye(4)), dtype=float)
        visual.apply_transform(transform)
        collision.apply_transform(transform)
        parts.append((part["name"], visual, collision))
    return plan, parts


def sampled_faces(mesh, limit=5000):
    if len(mesh.faces) <= limit:
        return mesh.faces
    ids = np.linspace(0, len(mesh.faces) - 1, limit, dtype=int)
    return mesh.faces[ids]


def bounds(parts):
    all_bounds = np.vstack([m.bounds for _, m, _ in parts])
    low, high = all_bounds.min(axis=0), all_bounds.max(axis=0)
    center = (low + high) / 2
    radius = max(float(np.max(high - low)) / 2, 1e-6) * 1.12
    return center, radius


def setup_axis(ax, center, radius, title):
    ax.set_title(title, fontsize=12, pad=12)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.view_init(elev=22, azim=-58)


def mesh_figure(plan, parts, output):
    center, radius = bounds(parts)
    colors = plt.get_cmap("tab10")(np.linspace(0, .9, len(parts)))
    fig = plt.figure(figsize=(11, 6.6), dpi=160)
    ax = fig.add_subplot(111, projection="3d")
    setup_axis(ax, center, radius, f"{plan['name']}  |  textured/color mesh")
    for color, (name, mesh, _) in zip(colors, parts):
        faces = sampled_faces(mesh)
        verts = mesh.vertices[faces]
        if mesh.visual.kind == "vertex" and len(mesh.visual.vertex_colors) == len(mesh.vertices):
            face_colors = mesh.visual.vertex_colors[faces][:, :, :3].mean(axis=1) / 255.0
            face_colors = np.c_[face_colors, np.full(len(face_colors), .96)]
        else:
            face_colors = np.tile(np.r_[color[:3], .96], (len(faces), 1))
        ax.add_collection3d(Poly3DCollection(verts, facecolors=face_colors, edgecolors="none", linewidths=0))
    handles = [plt.Line2D([0], [0], marker="s", linestyle="", markersize=9, color=c, label=n) for c, (n, _, _) in zip(colors, parts)]
    ax.legend(handles=handles, loc="upper left", frameon=True, fontsize=9)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def collision_figure(plan, parts, output):
    center, radius = bounds([(n, c, c) for n, _, c in parts])
    colors = plt.get_cmap("tab10")(np.linspace(0, .9, len(parts)))
    fig = plt.figure(figsize=(11, 6.6), dpi=160)
    ax = fig.add_subplot(111, projection="3d")
    setup_axis(ax, center, radius, f"{plan['name']}  |  exact collision wireframe")
    for color, (name, _, mesh) in zip(colors, parts):
        faces = sampled_faces(mesh, 2400)
        # Draw triangle outlines.  Duplicates are removed to keep dense meshes readable.
        edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        edges = np.sort(edges, axis=1)
        edges = np.unique(edges, axis=0)
        if len(edges) > 5000:
            edges = edges[np.linspace(0, len(edges) - 1, 5000, dtype=int)]
        segments = mesh.vertices[edges]
        ax.add_collection3d(Line3DCollection(segments, colors=[color], linewidths=.35, alpha=.55))
    handles = [plt.Line2D([0], [0], color=c, linewidth=2, label=n) for c, (n, _, _) in zip(colors, parts)]
    ax.legend(handles=handles, loc="upper left", frameon=True, fontsize=9)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/structure-operator-regression-20261120"))
    parser.add_argument("--structure-plan", type=Path)
    parser.add_argument("--collision-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any((args.structure_plan, args.collision_dir, args.output)):
        if not all((args.structure_plan, args.collision_dir, args.output)):
            parser.error("--structure-plan, --collision-dir and --output must be supplied together")
        plan = json.loads(args.structure_plan.read_text())
        collision = json.loads((args.collision_dir / "collision_plan.json").read_text())
        sources = {part["name"]: part["collision"] for part in collision["parts"]}
        parts = []
        for part in plan["parts"]:
            name = part["name"]
            mesh = trimesh.load(args.collision_dir / sources[name], force="mesh", process=False)
            mesh.apply_transform(np.asarray(part["rest_transform"]))
            if plan.get("frame", {}).get("up_axis") == "+Y":
                mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            parts.append((name, mesh, mesh))
        collision_figure(plan, parts, args.output)
        return
    root = args.root.resolve()
    for case_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        plan, parts = load_case(case_dir)
        mesh_figure(plan, parts, case_dir / "textured_mesh_preview.jpg")
        collision_figure(plan, parts, case_dir / "collision_wireframe_preview.jpg")
        print(case_dir)


if __name__ == "__main__":
    main()
