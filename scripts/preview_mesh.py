#!/usr/bin/env python3
"""Preview a GLB (including hinge scenes) or compare a generation manifest.

Canonical camera labels do not identify the physical front/back of an object.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont
from pytorch3d.renderer import (
    AmbientLights,
    BlendParams,
    DirectionalLights,
    FoVOrthographicCameras,
    HardPhongShader,
    MeshRasterizer,
    MeshRenderer,
    RasterizationSettings,
    TexturesUV,
    TexturesVertex,
    look_at_view_transform,
)
from pytorch3d.structures import Meshes

VIEWS = [
    ("Front", (0, 0, 3), (0, 1, 0)),
    ("Top", (0, 3, 0), (0, 0, -1)),
    ("Right", (3, 0, 0), (0, 1, 0)),
    ("Back", (0, 0, -3), (0, 1, 0)),
    ("Left", (-3, 0, 0), (0, 1, 0)),
    ("Oblique", (2, 1.5, 3), (0, 1, 0)),
]


def load_mesh(path, door_angle=None):
    if door_angle is None:
        return trimesh.load(path, force="mesh", process=False)
    scene = trimesh.load(path, force="scene", process=False)
    node = "door_hinge"
    if node not in scene.graph.nodes:
        raise ValueError("This asset has no door_hinge node")
    parent = scene.graph.transforms.parents[node]
    pivot = scene.graph.get(node, frame_from=parent)[0].copy()
    scene.graph.update(
        frame_to=node,
        frame_from=parent,
        matrix=pivot
        @ trimesh.transformations.rotation_matrix(math.radians(door_angle), [0, 1, 0]),
    )
    return scene.to_mesh()


def render(mesh, eye, up, size, scale, clay=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vertices = (mesh.vertices - mesh.bounds.mean(0)) / scale
    if mesh.visual.kind == "texture" and not clay:
        material = mesh.visual.material
        texture = getattr(material, "baseColorTexture", None)
        if texture is None:
            texture = getattr(material, "image", None)
        if texture is None:
            raise ValueError("Texture material has no image")
        textures = TexturesUV(
            maps=torch.tensor(
                np.asarray(texture.convert("RGB"))[None] / 255.0,
                dtype=torch.float32,
                device=device,
            ),
            faces_uvs=torch.tensor(mesh.faces[None], dtype=torch.int64, device=device),
            verts_uvs=torch.tensor(
                mesh.visual.uv[None], dtype=torch.float32, device=device
            ),
        )
    else:
        colors = (
            np.full((len(vertices), 3), 0.7)
            if clay
            else mesh.visual.vertex_colors[:, :3] / 255.0
        )
        textures = TexturesVertex(
            verts_features=[torch.tensor(colors, dtype=torch.float32, device=device)]
        )
    model = Meshes(
        verts=[torch.tensor(vertices, dtype=torch.float32, device=device)],
        faces=[torch.tensor(mesh.faces, dtype=torch.int64, device=device)],
        textures=textures,
    )
    R, T = look_at_view_transform(eye=(eye,), up=(up,), device=device)
    camera = FoVOrthographicCameras(
        device=device, R=R, T=T, min_x=-0.72, max_x=0.72, min_y=-0.72, max_y=0.72
    )
    lights = (
        DirectionalLights(
            device=device,
            direction=(eye,),
            ambient_color=((0.35,) * 3,),
            diffuse_color=((0.65,) * 3,),
            specular_color=((0,) * 3,),
        )
        if clay
        else AmbientLights(device=device)
    )
    renderer = MeshRenderer(
        MeshRasterizer(
            cameras=camera,
            raster_settings=RasterizationSettings(
                image_size=size,
                faces_per_pixel=1,
                bin_size=64,
                max_faces_per_bin=max(50000, len(mesh.faces) + 1),
                perspective_correct=False,
            ),
        ),
        HardPhongShader(
            device=device,
            cameras=camera,
            lights=lights,
            blend_params=BlendParams(background_color=(1, 1, 1)),
        ),
    )
    with torch.inference_mode():
        pixels = renderer(model)[0, ..., :3].clamp(0, 1).cpu().numpy()
    return Image.fromarray(np.rint(pixels * 255).astype(np.uint8))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument(
        "input",
        type=Path,
        help="GLB file or multiview output directory with manifest.json",
    )
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--font", type=Path)
    p.add_argument("--three-views", action="store_true")
    p.add_argument("--clay", action="store_true")
    p.add_argument(
        "--door-angle",
        type=float,
        help="Rotate door_hinge for this preview only, in degrees",
    )
    p.add_argument("--size", type=int, default=380)
    a = p.parse_args()
    if a.size < 32:
        p.error("--size must be at least 32")
    is_manifest = a.input.is_dir()
    if is_manifest:
        if a.door_angle is not None:
            p.error("--door-angle takes an individual scene file")
        rows = json.loads((a.input / "manifest.json").read_text())["runs"]
        meshes = [load_mesh(Path(r["directory"]) / "mesh.glb") for r in rows]
        views = VIEWS[: 3 if a.three_views else 4]
        cols = len(views)
        labels = [
            f"{r['mode']} / {r.get('anchor', '')} / seed {r['seed']}" for r in rows
        ]
        output = a.output or a.input / "comparison.jpg"
    else:
        rows = [{}]
        meshes = [load_mesh(a.input, a.door_angle)]
        views = VIEWS[:3] if a.three_views else VIEWS
        cols = 3
        labels = [a.input.name]
        output = a.output or a.input.with_suffix(".jpg")
    if not meshes:
        raise ValueError("Manifest has no generated runs")
    scale = max(float(m.extents.max()) for m in meshes)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Empty or invalid mesh bounds")
    font = ImageFont.truetype(str(a.font), 21) if a.font else ImageFont.load_default()
    size = a.size
    rows_per_mesh = math.ceil(len(views) / cols)
    block_height = rows_per_mesh * (size + 26) + 32
    sheet = Image.new("RGB", (cols * size, 35 + block_height * len(meshes)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (10, 8),
        "Canonical views / same scale / " + ("clay" if a.clay else "original colors"),
        fill="black",
        font=font,
    )
    checks = []
    for i, (label, mesh) in enumerate(zip(labels, meshes)):
        top = 35 + i * block_height
        draw.text((10, top + 4), label, fill="black", font=font)
        for j, (name, eye, up) in enumerate(views):
            x, y = (j % cols) * size, top + 32 + (j // cols) * (size + 26)
            draw.text((x + 10, y + 3), name, fill="black", font=font)
            sheet.paste(render(mesh, eye, up, size, scale, a.clay), (x, y + 26))
        checks.append(
            {
                "label": label,
                "watertight": bool(mesh.is_watertight),
                "finite_vertices": bool(np.isfinite(mesh.vertices).all()),
                "winding_consistent": bool(mesh.is_winding_consistent),
                "extents": mesh.extents.tolist(),
                "structure_status": "not_automatically_verified",
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    if is_manifest:
        (a.input / "geometry_checks.json").write_text(json.dumps(checks, indent=2))
    print(output)


if __name__ == "__main__":
    main()
