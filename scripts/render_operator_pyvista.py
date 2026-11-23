#!/usr/bin/env python3
"""Render regression meshes and exact collision wireframes with VTK."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh


def polydata(mesh):
    faces = np.c_[np.full(len(mesh.faces), 3, dtype=np.int64), mesh.faces].ravel()
    data = pv.PolyData(np.asarray(mesh.vertices), faces)
    colors = np.asarray(mesh.visual.vertex_colors)
    if colors.shape == (len(mesh.vertices), 4):
        data.point_data["RGB"] = colors[:, :3].astype(np.uint8)
    return data


def meshes(case_dir):
    plan = json.loads((case_dir / "structure_plan.json").read_text())
    rows = []
    for part in plan["parts"]:
        transform = np.asarray(part.get("rest_transform", np.eye(4)), dtype=float)
        visual = trimesh.load(case_dir / part["visual"], force="mesh", process=False)
        collision = trimesh.load(case_dir / "interaction" / "collision" / "parts" / part["name"] / "collision.obj", force="mesh", process=False)
        visual.apply_transform(transform)
        collision.apply_transform(transform)
        rows.append((part["name"], visual, collision))
    return plan, rows


def camera(plotter, mesh_list):
    bounds = np.vstack([m.bounds for m in mesh_list])
    low, high = bounds.min(axis=0), bounds.max(axis=0)
    center = (low + high) / 2
    radius = max(float(np.max(high - low)), 1e-6)
    plotter.set_focus(center)
    plotter.set_position(center + np.array([1.8, -2.0, 1.35]) * radius)
    plotter.set_viewup((0, 0, 1))


def render(case_dir):
    plan, rows = meshes(case_dir)
    colors = [(55, 115, 185), (210, 95, 85), (70, 170, 155), (210, 150, 60)]
    mesh_plot = pv.Plotter(off_screen=True, window_size=(1000, 760))
    for idx, (name, visual, _) in enumerate(rows):
        data = polydata(visual)
        kwargs = {"smooth_shading": True, "lighting": True, "show_edges": False}
        if "RGB" in data.point_data:
            kwargs.update(scalars="RGB", rgb=True)
        else:
            kwargs.update(color=colors[idx % len(colors)])
        mesh_plot.add_mesh(data, name=name, **kwargs)
    camera(mesh_plot, [row[1] for row in rows])
    mesh_plot.add_text(f"{plan['name']} | textured/color mesh", font_size=13)
    mesh_plot.set_background("white")
    mesh_plot.show(screenshot=str(case_dir / "textured_mesh_preview.jpg"), auto_close=True)

    collision_plot = pv.Plotter(off_screen=True, window_size=(1000, 760))
    for idx, (name, _, collision) in enumerate(rows):
        collision_plot.add_mesh(polydata(collision), name=name, style="wireframe", color=colors[idx % len(colors)], line_width=1.3, lighting=False)
    camera(collision_plot, [row[2] for row in rows])
    collision_plot.add_text(f"{plan['name']} | exact collision wireframe", font_size=13)
    collision_plot.set_background("white")
    collision_plot.show(screenshot=str(case_dir / "collision_wireframe_preview.jpg"), auto_close=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/structure-operator-regression-20261120"))
    args = parser.parse_args()
    for case_dir in sorted(p for p in args.root.resolve().iterdir() if p.is_dir()):
        render(case_dir)
        print(case_dir)


if __name__ == "__main__":
    main()
