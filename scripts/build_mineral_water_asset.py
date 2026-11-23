#!/usr/bin/env python3
"""Build a small, textured mineral-water bottle from the episode RGB evidence.

The source frame only shows the bottle at low resolution on the floor.  The
asset therefore uses the observable white plastic / blue closure palette and
keeps the label as a separate, editable texture around a conventional PET
bottle profile.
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
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from trimesh.visual.material import PBRMaterial, SimpleMaterial
from trimesh.visual.texture import TextureVisuals


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "raw-data/episode_11_065846_69_120013_glove.hdf5"
OUT = ROOT / "outputs/reconstructed-meshes"


def _lathe(profile: list[tuple[float, float]], sections: int = 128) -> trimesh.Trimesh:
    """Revolve a (radius, height) profile about the Y axis."""
    verts = []
    for radius, height in profile:
        for i in range(sections):
            angle = 2.0 * math.pi * i / sections
            verts.append((radius * math.cos(angle), height, radius * math.sin(angle)))
    faces = []
    for j in range(len(profile) - 1):
        for i in range(sections):
            a = j * sections + i
            b = j * sections + (i + 1) % sections
            c = (j + 1) * sections + (i + 1) % sections
            d = (j + 1) * sections + i
            faces.extend(((a, b, c), (a, c, d)))
    mesh = trimesh.Trimesh(vertices=np.asarray(verts), faces=np.asarray(faces), process=False)
    mesh.remove_unreferenced_vertices()
    return mesh


def _band_mesh(radius: float, bottom: float, top: float, sections: int = 160) -> trimesh.Trimesh:
    """Closed cylindrical label carrier with seam-free cylindrical UVs."""
    verts = []
    for height in (bottom, top):
        for i in range(sections):
            angle = 2.0 * math.pi * i / sections
            verts.append((radius * math.cos(angle), height, radius * math.sin(angle)))
    faces = []
    uv = []
    for i in range(sections):
        j = (i + 1) % sections
        faces.extend(((i, j, sections + j), (i, sections + j, sections + i)))
    for v in (0.0, 1.0):
        for i in range(sections):
            uv.append((i / sections, v))
    mesh = trimesh.Trimesh(vertices=np.asarray(verts), faces=np.asarray(faces), process=False)
    mesh.visual = TextureVisuals(uv=np.asarray(uv), image=_label_texture())
    return mesh


def _material(color, *, roughness=0.42, metallic=0.0, alpha_mode="OPAQUE"):
    try:
        return PBRMaterial(
            baseColorFactor=(*color[:3], color[3] if len(color) > 3 else 255),
            roughnessFactor=roughness,
            metallicFactor=metallic,
            alphaMode=alpha_mode,
        )
    except TypeError:
        return SimpleMaterial(diffuse=color)


def _font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _label_texture() -> Image.Image:
    width, height = 2048, 512
    image = Image.new("RGB", (width, height), (247, 250, 249))
    draw = ImageDraw.Draw(image)
    # The source frame gives a dark cobalt-blue closure and cool, near-white PET.
    blue = (28, 67, 170)
    cyan = (79, 166, 219)
    pale = (218, 240, 247)
    draw.rectangle((0, 0, width, 42), fill=blue)
    draw.rectangle((0, height - 36, width, height), fill=blue)
    # Water-like diagonal bands remain visible around the whole circumference.
    for offset in (-180, 350, 880, 1410):
        points = [
            (offset, height),
            (offset + 220, height),
            (offset + 620, 120),
            (offset + 470, 70),
        ]
        draw.polygon(points, fill=pale)
        draw.line([(offset + 100, height), (offset + 530, 92)], fill=cyan, width=26)
    draw.ellipse((120, 120, 360, 360), fill=(235, 248, 251), outline=cyan, width=8)
    draw.arc((155, 151, 325, 315), 205, 338, fill=blue, width=12)
    draw.text((405, 126), "MINERAL", fill=blue, font=_font(92, bold=True))
    draw.text((414, 244), "NATURAL WATER", fill=(31, 94, 151), font=_font(47, bold=True))
    # A compact Chinese-like label cue without claiming an unreadable brand name.
    draw.text((1510, 145), "WATER", fill=blue, font=_font(48, bold=True))
    draw.text((1510, 214), "550 mL", fill=(31, 94, 151), font=_font(42, bold=True))
    # Keep the print slightly matte, like the photographed wrap label.
    return image.filter(ImageFilter.GaussianBlur(radius=0.25))


def _source_crop() -> Path:
    """Extract the observed RGB crop and return its path for auditability."""
    video_path = OUT / "source_rgb_camera0.mkv"
    OUT.mkdir(parents=True, exist_ok=True)
    if not video_path.exists():
        with h5py.File(SOURCE, "r") as handle:
            blob = handle["dataset/observation/image/RGB_Camera0/data"][:].tobytes()
        video_path.write_bytes(blob)
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Could not decode RGB_Camera0 frame 0")
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # The bottle is the small horizontal white/blue object at the lower-right.
    crop = Image.fromarray(rgb).crop((1400, 880, 1920, 1200))
    path = OUT / "矿泉水_source_rgb_crop.png"
    crop.save(path)
    return path


def _preview(scene: trimesh.Scene, output: Path) -> None:
    """Create a lightweight CPU preview without requiring a GPU rasterizer."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 4), dpi=150)
    views = ((12, -28, "front"), (78, -28, "top"), (18, 35, "oblique"))
    for index, (elev, azim, title) in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, index, projection="3d")
        for mesh in scene.geometry.values():
            raw_vertices = np.asarray(mesh.vertices)
            # Matplotlib's vertical axis is Z, while the exported asset is Y-up.
            vertices = raw_vertices[:, [0, 2, 1]]
            faces = np.asarray(mesh.faces)
            # Poly3DCollection depth sorting is approximate. Hide the body faces
            # behind the printed sleeve in this diagnostic preview so the label
            # remains visible. The exported GLB still contains the complete body.
            if len(vertices) > 1000 and getattr(mesh.visual, "uv", None) is None:
                centers_y = raw_vertices[faces].mean(axis=1)[:, 1]
                faces = faces[(centers_y < 0.265) | (centers_y > 0.630)]
            colors = np.full((len(faces), 4), (0.76, 0.86, 0.88, 1.0))
            visual = mesh.visual
            if getattr(visual, "kind", "") == "texture" and getattr(visual, "uv", None) is not None:
                image = getattr(visual.material, "image", None)
                if image is None:
                    image = getattr(visual.material, "baseColorTexture", None)
                if image is None:
                    continue
                texture = np.asarray(image.convert("RGB")) / 255.0
                uv = np.asarray(visual.uv)
                centers = uv[faces].mean(axis=1)
                px = np.clip((centers[:, 0] * (texture.shape[1] - 1)).astype(int), 0, texture.shape[1] - 1)
                py = np.clip(((1 - centers[:, 1]) * (texture.shape[0] - 1)).astype(int), 0, texture.shape[0] - 1)
                colors[:, :3] = texture[py, px]
            elif getattr(visual, "vertex_colors", None) is not None:
                colors[:, :3] = np.asarray(visual.vertex_colors)[faces, :3].mean(axis=1) / 255.0
            poly = Poly3DCollection(vertices[faces], facecolors=colors, linewidths=0.0)
            ax.add_collection3d(poly)
        ax.set_xlim(-0.24, 0.24)
        ax.set_ylim(-0.24, 0.24)
        ax.set_zlim(0.0, 1.10)
        ax.set_box_aspect((0.46, 0.46, 1.1))
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_title(title, pad=4, fontsize=10)
    fig.subplots_adjust(left=0, right=1, top=0.90, bottom=0)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    source_crop = _source_crop()
    body = _lathe(
        [
            (0.145, 0.00),
            (0.177, 0.025),
            (0.192, 0.075),
            (0.198, 0.135),
            (0.198, 0.690),
            (0.194, 0.735),
            (0.173, 0.785),
            (0.142, 0.835),
            (0.112, 0.885),
            (0.104, 0.930),
            (0.104, 1.000),
        ]
    )
    body.visual = trimesh.visual.ColorVisuals(mesh=body, vertex_colors=[199, 224, 230, 255])
    body.visual.material = _material((199, 224, 230, 255), roughness=0.28, alpha_mode="OPAQUE")

    # Keep a small visible clearance over the translucent PET surface so the
    # printed sleeve survives both depth-tested viewers and lightweight previews.
    label = _band_mesh(0.210, 0.275, 0.620)

    # Four shallow PET reinforcing ribs below and above the printed wrap.
    rib_parts = []
    for height in (0.105, 0.165, 0.690, 0.735):
        rib = _lathe([(0.198, height - 0.009), (0.2015, height), (0.198, height + 0.009)], sections=128)
        rib.visual = trimesh.visual.ColorVisuals(mesh=rib, vertex_colors=[190, 215, 222, 255])
        rib.visual.material = _material((190, 215, 222, 255), roughness=0.3)
        rib_parts.append(rib)

    neck_ring = _lathe([(0.105, 0.915), (0.112, 0.923), (0.112, 0.952), (0.105, 0.960)], sections=128)
    neck_ring.visual = trimesh.visual.ColorVisuals(mesh=neck_ring, vertex_colors=[178, 205, 216, 255])
    neck_ring.visual.material = _material((178, 205, 216, 255), roughness=0.32)

    cap = _lathe([(0.111, 0.955), (0.123, 0.970), (0.123, 1.065), (0.111, 1.080)], sections=64)
    cap.visual = trimesh.visual.ColorVisuals(mesh=cap, vertex_colors=[26, 57, 158, 255])
    cap.visual.material = _material((26, 57, 158, 255), roughness=0.48)
    cap_parts = [cap]
    for height in np.linspace(0.975, 1.055, 12):
        ring = _lathe([(0.123, height - 0.003), (0.128, height), (0.123, height + 0.003)], sections=64)
        ring.visual = trimesh.visual.ColorVisuals(mesh=ring, vertex_colors=[22, 48, 138, 255])
        ring.visual.material = _material((22, 48, 138, 255), roughness=0.5)
        cap_parts.append(ring)

    scene = trimesh.Scene()
    scene.add_geometry(body, node_name="plastic_bottle_body")
    scene.add_geometry(label, node_name="printed_wrap_label")
    for i, rib in enumerate(rib_parts):
        scene.add_geometry(rib, node_name=f"body_rib_{i}")
    scene.add_geometry(neck_ring, node_name="neck_ring")
    for i, part in enumerate(cap_parts):
        scene.add_geometry(part, node_name=f"blue_cap_{i}")
    glb = OUT / "矿泉水.glb"
    scene.export(glb)
    _label_texture().save(OUT / "矿泉水_label.png")
    _preview(scene, OUT / "矿泉水.jpg")

    record = {
        "status": "generated",
        "source": SOURCE.name,
        "camera": "RGB_Camera0",
        "frame_index": 0,
        "source_rgb_crop": source_crop.name,
        "mesh": glb.name,
        "mesh_method": "profiled PET bottle with separate textured wrap label",
        "faces": int(sum(len(mesh.faces) for mesh in scene.geometry.values())),
        "vertices": int(sum(len(mesh.vertices) for mesh in scene.geometry.values())),
        "preview": "矿泉水.jpg",
        "label_texture": "矿泉水_label.png",
        "appearance": {
            "body": "cool translucent-white plastic approximation",
            "label": "blue-and-white water label inferred from source RGB palette",
            "closure": "cobalt-blue ribbed cap",
        },
        "note": "The source view is a small oblique floor view. Label typography and hidden surfaces are reconstructed approximately.",
    }
    (OUT / "矿泉水_asset.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    manifest_path = OUT / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"episodes": [], "existing_meshes_from_reference": {}, "assets": {}}
    manifest.setdefault("assets", {})["矿泉水"] = record
    manifest.pop("without_standalone_mesh", None)
    manifest["mesh_coordinates"] = "Canonical GLB, y-up; scale not calibrated to meters."
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return record


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
