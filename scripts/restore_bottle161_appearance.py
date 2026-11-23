#!/usr/bin/env python3
"""Restore the visible appearance of the episode 161 water bottle.

The structured bottle mesh already has the measured bottle and cap geometry.
This pass replaces the placeholder blue body texture with a PET appearance and
an evidence-based red/white landscape label sampled from the close RGB view.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import h5py
import matplotlib
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "raw-data/episode_161_145516_58_120120_glove.hdf5"
INPUT = ROOT / "outputs/cap_unscrewing_bottle_hf"
OUT = ROOT / "outputs/bottle161-appearance-restored"


def decode_source_frame() -> Image.Image:
    """Decode the close camera frame containing the label and cap."""
    video = OUT / "source_rgb_camera3.hevc"
    OUT.mkdir(parents=True, exist_ok=True)
    if not video.exists():
        with h5py.File(SOURCE, "r") as handle:
            video.write_bytes(handle["dataset/observation/image/RGB_Camera3/data"][:].tobytes())
    cap = cv2.VideoCapture(str(video))
    frame = None
    ok = False
    # HEVC seeking can land on a nearby keyframe. Decode sequentially so the
    # recorded frame index is deterministic across OpenCV/FFmpeg versions.
    for index in range(1006):
        ok, frame = cap.read()
        if not ok:
            break
    cap.release()
    if not ok:
        raise RuntimeError("Could not decode RGB_Camera3 frame 800")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def make_label_texture(frame: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Create a wrap texture from the observed white/red/green label design."""
    # At frame 800 the bottle is close to RGB_Camera3.  Rotate the bottle axis
    # upright, then retain the printed label rather than the tabletop.
    reference = frame.crop((0, 60, 900, 760)).rotate(90, expand=True)
    reference.save(OUT / "source_label_reference.png")

    width, height = 2048, 512
    texture = Image.new("RGB", (width, height), (248, 248, 244))
    draw = ImageDraw.Draw(texture)
    # The dark green edge lines and the broad red lower block are visible in
    # every close view of the source bottle.
    draw.rectangle((0, 0, width, 15), fill=(31, 76, 66))
    draw.rectangle((0, height - 15, width, height), fill=(31, 76, 66))
    draw.rectangle((0, 278, width, height - 16), fill=(177, 35, 30))
    # Use the photographed mountain/water panel as the central front graphic.
    landscape = reference.crop((285, 0, 625, 330)).convert("RGB")
    landscape = ImageEnhance.Color(landscape).enhance(1.10)
    landscape = ImageEnhance.Contrast(landscape).enhance(1.05)
    landscape = landscape.resize((720, 210), Image.Resampling.LANCZOS)
    texture.paste(landscape, (560, 38))
    draw = ImageDraw.Draw(texture)
    draw.rectangle((555, 33, 1285, 253), outline=(52, 93, 101), width=5)
    # A small QR-like block and the compact printed information area are
    # visible below the image in the close frame.
    qr = reference.crop((420, 300, 555, 445)).convert("RGB").resize((116, 116), Image.Resampling.LANCZOS)
    texture.paste(qr, (1190, 154))
    draw.rectangle((1185, 149, 1321, 275), outline=(245, 245, 239), width=5)
    for y in (176, 199, 222, 245):
        draw.rectangle((760, y, 1110, y + 8), fill=(97, 96, 91))
    draw.rectangle((632, 266, 1140, 274), fill=(155, 54, 47))
    # White Chinese text blocks on the red lower band retain the observed
    # typography rhythm without inventing a brand name from unreadable pixels.
    for row, y in enumerate((312, 350, 388, 426)):
        for x in range(170 + (row % 2) * 32, 1870, 120):
            draw.rounded_rectangle((x, y, x + 78, y + 11), radius=3, fill=(249, 235, 224))
    draw.line((0, 16, width, 16), fill=(219, 228, 221), width=4)
    draw.line((0, height - 16, width, height - 16), fill=(219, 228, 221), width=4)
    texture = texture.filter(ImageFilter.GaussianBlur(radius=0.18))
    texture.save(OUT / "bottle_label.png")
    return texture, reference


def rasterize_body_texture(mesh: trimesh.Trimesh) -> Image.Image:
    """Create the clear PET base texture for the existing UV atlas."""
    size = 1024
    pixels = np.zeros((size, size, 4), dtype=np.uint8)
    # Clear PET base. Alpha is kept lower away from the printed sleeve.
    pixels[..., :3] = (205, 229, 232)
    pixels[..., 3] = 76
    return Image.fromarray(pixels, mode="RGBA")


def make_label_mesh(texture: Image.Image) -> trimesh.Trimesh:
    """Add a finely tessellated sleeve so the label remains continuous."""
    sections, rings = 160, 9
    bottom, top, radius = 0.027, 0.159, 0.03335
    vertices = []
    uv = []
    for ring in range(rings):
        v = ring / (rings - 1)
        y = bottom + (top - bottom) * v
        for section in range(sections):
            u = section / sections
            angle = 2.0 * math.pi * u
            vertices.append((radius * math.cos(angle), y, radius * math.sin(angle)))
            uv.append((u, v))
    faces = []
    for ring in range(rings - 1):
        for section in range(sections):
            nxt = (section + 1) % sections
            a = ring * sections + section
            b = ring * sections + nxt
            c = (ring + 1) * sections + nxt
            d = (ring + 1) * sections + section
            faces.extend(((a, b, c), (a, c, d)))
    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=float),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    mesh.visual = TextureVisuals(uv=np.asarray(uv, dtype=float), image=texture.convert("RGB"))
    mesh.visual.material = material(texture.convert("RGB"), alpha_mode="OPAQUE", roughness=0.55)
    return mesh


def material(texture: Image.Image, *, alpha_mode: str = "BLEND", roughness: float = 0.38) -> PBRMaterial:
    return PBRMaterial(
        baseColorTexture=texture,
        baseColorFactor=(255, 255, 255, 255),
        roughnessFactor=roughness,
        metallicFactor=0.0,
        alphaMode=alpha_mode,
        doubleSided=True,
    )


def set_materials(body: trimesh.Trimesh, cap: trimesh.Trimesh, body_texture: Image.Image) -> None:
    body.visual = TextureVisuals(uv=np.asarray(body.visual.uv), image=body_texture)
    body.visual.material = material(body_texture, alpha_mode="BLEND", roughness=0.29)
    # The source close view shows a saturated red closure.  Keep the existing
    # cap UVs and texture while correcting the material tint for consistent GLB viewers.
    cap_image = getattr(cap.visual.material, "baseColorTexture", None)
    if cap_image is None:
        cap_image = Image.new("RGB", (1024, 1024), (206, 32, 27))
    cap.visual = TextureVisuals(uv=np.asarray(cap.visual.uv), image=cap_image)
    cap.visual.material = material(cap_image.convert("RGB"), alpha_mode="OPAQUE", roughness=0.47)


def preview(body: trimesh.Trimesh, label: trimesh.Trimesh, cap: trimesh.Trimesh, output: Path) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scene = trimesh.Scene([body, label, cap])
    fig = plt.figure(figsize=(12, 4), dpi=150)
    views = ((10, -28, "front"), (72, -28, "top"), (16, 35, "oblique"))
    for index, (elev, azim, title) in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, index, projection="3d")
        for mesh in scene.geometry.values():
            raw = np.asarray(mesh.vertices)
            xyz = raw[:, [0, 2, 1]]
            faces = np.asarray(mesh.faces)
            visual = mesh.visual
            colors = np.zeros((len(faces), 4), dtype=float)
            uv = np.asarray(visual.uv)
            image = np.asarray(visual.material.baseColorTexture.convert("RGBA"))
            centers = uv[faces].mean(axis=1)
            px = np.clip((centers[:, 0] * (image.shape[1] - 1)).astype(int), 0, image.shape[1] - 1)
            py = np.clip(((1.0 - centers[:, 1]) * (image.shape[0] - 1)).astype(int), 0, image.shape[0] - 1)
            colors[:, :3] = image[py, px, :3] / 255.0
            colors[:, 3] = 1.0 if mesh is label else np.maximum(0.30, image[py, px, 3] / 255.0)
            ax.add_collection3d(Poly3DCollection(xyz[faces], facecolors=colors, linewidths=0.0))
        ax.set_xlim(-0.04, 0.04)
        ax.set_ylim(-0.04, 0.04)
        ax.set_zlim(0.0, 0.235)
        ax.set_box_aspect((0.08, 0.08, 0.235))
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_title(title, pad=4, fontsize=10)
    fig.subplots_adjust(left=0, right=1, top=0.90, bottom=0)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = decode_source_frame()
    label, reference = make_label_texture(frame)
    body_scene = trimesh.load(INPUT / "bottle_body/mesh.glb", force="scene")
    cap_scene = trimesh.load(INPUT / "bottle_cap/mesh.glb", force="scene")
    body = next(iter(body_scene.geometry.values())).copy()
    cap = next(iter(cap_scene.geometry.values())).copy()
    body_texture = rasterize_body_texture(body)
    body_texture.save(OUT / "bottle_body_appearance.png")
    set_materials(body, cap, body_texture)
    label_mesh = make_label_mesh(label)

    body_scene_out = trimesh.Scene()
    body_scene_out.add_geometry(body, node_name="bottle_body")
    body_scene_out.add_geometry(label_mesh, node_name="printed_label")
    body_scene_out.export(OUT / "bottle_body.glb")
    cap_scene_out = trimesh.Scene()
    cap_scene_out.add_geometry(cap, node_name="bottle_cap")
    cap_scene_out.export(OUT / "bottle_cap.glb")
    assembled = trimesh.Scene()
    assembled.add_geometry(body, node_name="bottle_body")
    assembled.add_geometry(label_mesh, node_name="printed_label")
    assembled.add_geometry(cap, node_name="bottle_cap")
    assembled.export(OUT / "bottle161_appearance.glb")
    preview(body, label_mesh, cap, OUT / "bottle161_appearance_preview.jpg")

    report = {
        "status": "appearance_restored",
        "source_hdf5": str(SOURCE.resolve()),
        "source_stream": "RGB_Camera3",
        "source_frame": 1005,
        "input_asset": str(INPUT.resolve()),
        "assembled_mesh": "bottle161_appearance.glb",
        "parts": {"body": "bottle_body.glb", "cap": "bottle_cap.glb"},
        "textures": {
            "body": "bottle_body_appearance.png",
            "label": "bottle_label.png",
            "source_reference": "source_label_reference.png",
        },
        "appearance": {
            "body": "clear PET plastic with low-alpha cool highlights",
            "label": "white and red wrap with green edge lines and photographed mountain/water panel",
            "cap": "red ribbed plastic cap",
        },
        "geometry_source": "outputs/cap_unscrewing_bottle_hf structured body and cap meshes",
        "label_height_m": [0.032, 0.158],
    }
    (OUT / "appearance_restoration.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
