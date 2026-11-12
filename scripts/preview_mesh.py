#!/usr/bin/env python3
"""Render an exported mesh from six directions using PyTorch3D."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
import trimesh
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    TexturesVertex,
    TexturesUV,
    FoVPerspectiveCameras,
    RasterizationSettings,
    MeshRasterizer,
    MeshRenderer,
    SoftPhongShader,
    AmbientLights,
    look_at_view_transform,
)

p = argparse.ArgumentParser()
p.add_argument("mesh", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
mesh = trimesh.load(args.mesh, force="mesh", process=False)
v = mesh.vertices.copy()
v = (v - mesh.bounds.mean(0)) / mesh.extents.max()
device = "cuda"
if mesh.visual.kind == "texture":
    material = mesh.visual.material
    texture = (
        material.baseColorTexture
        if hasattr(material, "baseColorTexture")
        else material.image
    )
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
    colors = mesh.visual.vertex_colors
    textures = TexturesVertex(
        verts_features=[
            torch.tensor(colors[:, :3] / 255.0, dtype=torch.float32, device=device)
        ]
    )
model = Meshes(
    verts=[torch.tensor(v, dtype=torch.float32, device=device)],
    faces=[torch.tensor(mesh.faces, dtype=torch.int64, device=device)],
    textures=textures,
)
sheet = Image.new("RGB", (1536, 1080), "white")
draw = ImageDraw.Draw(sheet)
views = [(80, 0), (30, 0), (5, 0), (-80, 0), (30, 120), (30, 240)]
for i, (elev, azim) in enumerate(views):
    R, T = look_at_view_transform(dist=1.8, elev=elev, azim=azim, device=device)
    cameras = FoVPerspectiveCameras(device=device, R=R, T=T, fov=42)
    renderer = MeshRenderer(
        MeshRasterizer(
            cameras=cameras,
            raster_settings=RasterizationSettings(
                image_size=512,
                blur_radius=0.0,
                faces_per_pixel=1,
                bin_size=64,
                max_faces_per_bin=max(50000, len(mesh.faces) + 1),
            ),
        ),
        SoftPhongShader(
            device=device, cameras=cameras, lights=AmbientLights(device=device)
        ),
    )
    with torch.no_grad():
        pixels = renderer(model)[0, :, :, :3].clamp(0, 1).cpu().numpy()
    x, y = (i % 3) * 512, (i // 3) * 540
    sheet.paste(Image.fromarray((pixels * 255).astype(np.uint8)), (x, y + 28))
    draw.text((x + 12, y + 8), f"elevation {elev}, azimuth {azim}", fill="black")
args.output.parent.mkdir(parents=True, exist_ok=True)
sheet.save(args.output)
print(args.output)
