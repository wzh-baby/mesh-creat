#!/usr/bin/env python3
"""Render textured and collision states for a compiled screw interface."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont


def _load(path, collision=False, colour=None):
    mesh = trimesh.load(path, force="mesh", process=False)
    if collision:
        colour = np.asarray(colour if colour is not None else [235, 105, 55, 255], dtype=np.uint8)
        mesh.visual.vertex_colors = np.tile(colour, (len(mesh.vertices), 1))
    else:
        # Convert the embedded PNG/MTL texture to vertex colours for a stable
        # multi-part render.  This preserves the texture appearance in the
        # comparison image without changing the mesh files.
        if mesh.visual.kind == "texture" and getattr(mesh.visual, "uv", None) is not None:
            material = mesh.visual.material
            image = getattr(material, "baseColorTexture", None) or getattr(material, "image", None)
            if image is not None:
                pixels = np.asarray(image.convert("RGBA"))
                uv = np.asarray(mesh.visual.uv, dtype=float)
                x = np.clip(np.rint(uv[:, 0] * (pixels.shape[1] - 1)).astype(int), 0, pixels.shape[1] - 1)
                y = np.clip(np.rint((1.0 - uv[:, 1]) * (pixels.shape[0] - 1)).astype(int), 0, pixels.shape[0] - 1)
                mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=pixels[y, x])
            elif hasattr(mesh.visual, "to_color"):
                mesh.visual = mesh.visual.to_color()
        elif mesh.visual.kind != "vertex" or len(mesh.visual.vertex_colors) != len(mesh.vertices):
            mesh.visual.vertex_colors = np.tile(np.array([180, 180, 180, 255], dtype=np.uint8), (len(mesh.vertices), 1))
    return mesh


def _state(meshes, names, axis, origin, lift):
    result = []
    rotation = trimesh.transformations.rotation_matrix(math.radians(360.0 * 0.65), axis, point=origin)
    for mesh, name in zip(meshes, names):
        item = mesh.copy()
        if name != names[0]:
            item.apply_transform(rotation)
            item.apply_translation(np.asarray(axis) * lift)
        result.append(item)
    return result


def _render(meshes, size=520, collision=False, focus_center=None, focus_scale=None):
    # Use the CPU matplotlib path because the bundled PyTorch3D extension is
    # CUDA-only on this host.  Face subsampling keeps previews responsive while
    # preserving the complete mesh files on disk.
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    all_vertices = np.vstack([np.asarray(mesh.vertices, dtype=np.float32) for mesh in meshes])
    center = (all_vertices.min(axis=0) + all_vertices.max(axis=0)) / 2.0 if focus_center is None else np.asarray(focus_center, dtype=float)
    scale = float(np.max(all_vertices.max(axis=0) - all_vertices.min(axis=0))) if focus_scale is None else float(focus_scale)
    scale = max(scale, 1e-6)
    figure = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    ax = figure.add_subplot(111, projection="3d")
    for mesh in meshes:
        vertices = (np.asarray(mesh.vertices, dtype=float) - center) / scale
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if len(faces) > 12000:
            faces = faces[np.linspace(0, len(faces) - 1, 12000, dtype=np.int64)]
        polygons = vertices[faces]
        colors = np.asarray(mesh.visual.vertex_colors[:, :3], dtype=float)[faces].mean(axis=1) / 255.0
        collection = Poly3DCollection(polygons, facecolors=colors, linewidths=0.02, edgecolors=colors, alpha=0.92)
        ax.add_collection3d(collection)
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(-0.55, 0.55)
    ax.set_zlim(-0.55, 0.55)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=-62)
    ax.set_axis_off()
    figure.patch.set_facecolor("white")
    ax.set_facecolor("white")
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=100, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def render(asset_dir, output, size=520):
    asset_dir = Path(asset_dir).resolve()
    plan = json.loads((asset_dir / "structure_plan.json").read_text())
    report = json.loads((asset_dir / "thread_interface_report.json").read_text())
    relation = next(item for item in report["interfaces"] if item.get("status") == "passed")
    parts = plan["parts"]
    names = [part["name"] for part in parts]
    visual = [_load(asset_dir / part["visual"]) for part in parts]
    collision_colours = ([55, 135, 235, 255], [235, 105, 55, 255])
    collision = [_load(asset_dir / part["collision"], collision=True, colour=collision_colours[min(index, 1)]) for index, part in enumerate(parts)]
    axis = np.asarray(relation["axis"], dtype=float)
    origin = np.asarray(relation["origin"], dtype=float)
    lift = float(relation["engagement_height_m"] + 0.008)
    assembled_focus = origin + axis * (relation["engagement_height_m"] * 0.5)
    separated_focus = origin + axis * (relation["engagement_height_m"] * 0.5 + lift * 0.5)
    focus_scale = max(float(relation["engagement_height_m"]) * 3.2, float(relation["female_radius_m"]) * 3.0)
    panels = [
        (_render(visual, size, focus_center=assembled_focus, focus_scale=focus_scale), "Textured mesh · assembled"),
        (_render(_state(visual, names, axis, origin, lift), size, focus_center=separated_focus, focus_scale=focus_scale), f"Textured mesh · separated +{lift * 1000:.1f} mm"),
        (_render(collision, size, collision=True, focus_center=assembled_focus, focus_scale=focus_scale), "Collision geometry · assembled"),
        (_render(_state(collision, names, axis, origin, lift), size, collision=True, focus_center=separated_focus, focus_scale=focus_scale), f"Collision geometry · separated +{lift * 1000:.1f} mm"),
    ]
    sheet = Image.new("RGB", (size * 2, size * 2 + 42), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), f"{asset_dir.name} · {relation['name']} · axis {relation['axis']}", fill="black", font=ImageFont.load_default())
    for i, (image, label) in enumerate(panels):
        x = (i % 2) * size
        y = 42 + (i // 2) * size
        sheet.paste(image, (x, y))
        draw.text((x + 12, y + 10), label, fill="black", font=ImageFont.load_default())
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=520)
    args = parser.parse_args()
    print(render(args.asset_dir, args.output, args.size))


if __name__ == "__main__":
    main()
