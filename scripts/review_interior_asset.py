"""Render calibrated cavity comparisons and pack the actual simulation asset."""

import argparse
import hashlib
import json
from functools import lru_cache
import os
from pathlib import Path
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

from articulation_fit import Housing
from articulation_views import EpisodeViews
from interior_reconstruction import CavityFrame


def read(path):
    return json.loads(path.read_text())


def open_scene(path):
    scene = trimesh.load_scene(path, process=False)
    meshes = {}
    for node in scene.graph.nodes_geometry:
        transform, geometry = scene.graph[node]
        mesh = scene.geometry[geometry].copy()
        mesh.apply_transform(transform)
        meshes[node] = mesh
    return meshes


def render(meshes, housing, camera, origin, size, scale):
    """Rasterize the exported triangles with perspective-correct atlas coordinates."""
    width, height = size
    rgb = np.full((height, width, 3), (231, 235, 237), np.uint8)
    depth = np.full((height, width), np.inf)
    _, _, rv, t = housing.views.cameras[camera]
    for mesh in meshes.values():
        verts = mesh.vertices
        z = (housing.world(verts) @ cv2.Rodrigues(rv)[0].T + t)[:, 2]
        proj = (housing.project(camera, verts) - origin) * scale
        uv = np.asarray(mesh.visual.uv)
        tex = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"))
        for face in mesh.faces:
            a, b, c = proj[face]
            lo = np.maximum(np.floor(proj[face].min(0)).astype(int), 0)
            hi = np.minimum(
                np.ceil(proj[face].max(0)).astype(int), [width - 1, height - 1]
            )
            if np.any(lo > hi) or min(z[face]) <= 0:
                continue
            ys, xs = np.mgrid[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
            dx, dy = xs + 0.5 - a[0], ys + 0.5 - a[1]
            bx, by = b - a
            cx, cy = c - a
            det = bx * cy - by * cx
            if abs(det) < 1e-7:
                continue
            u, v = (dx * cy - dy * cx) / det, (bx * dy - by * dx) / det
            w = np.stack((1 - u - v, u, v), axis=-1)
            q = w / z[face]
            inv = q.sum(-1)
            visible = (w.min(-1) >= 0) & (inv > 0) & (inv > 1 / depth[ys, xs])
            if not visible.any():
                continue
            y, x = ys[visible], xs[visible]
            depth[y, x] = 1 / inv[visible]
            st = (q[visible] @ uv[face]) * depth[y, x, None]
            ix = np.clip(
                np.rint(st[:, 0] * (tex.shape[1] - 1)).astype(int), 0, tex.shape[1] - 1
            )
            iy = np.clip(
                np.rint((1 - st[:, 1]) * (tex.shape[0] - 1)).astype(int),
                0,
                tex.shape[0] - 1,
            )
            rgb[y, x] = tex[iy, ix]
    return Image.fromarray(rgb)


def font(size):
    return ImageFont.truetype("DejaVuSans.ttf", size)


def section(meshes, housing, cavity, collision):
    """Cut exported surfaces through the aperture center; both panels share the scale."""
    image = Image.new("RGB", (800, 456), "#f0f3f4")
    draw = ImageDraw.Draw(image)
    f = CavityFrame(housing, cavity["face"])
    loop = np.array(cavity["opening_asset_m"])[:, f.axes]
    cut = loop[:, 0].mean()
    back = np.array(cavity["back_asset_m"])[:, f.axes]
    scale = min(655 / f.size[2], 297 / f.size[1])

    def pix(z, y):
        return (round(72 + z * scale), round(352 - y * scale))

    for name, mesh in meshes:
        segments = trimesh.intersections.mesh_plane(
            mesh, f.asset([1, 0, 0]), f.asset([cut, 0, 0])
        )
        if not len(segments):
            continue
        lines = [[pix(*p[f.axes][[2, 1]]) for p in seg] for seg in segments]
        accessory = name in cavity["accessory_ids"]
        color = "#248277" if accessory else "#405967"
        if collision:
            points = cv2.convexHull(np.array(lines, np.int32).reshape(-1, 2)).reshape(
                -1, 2
            )
            if len(points) > 2:
                draw.polygon(
                    [tuple(p) for p in points],
                    fill="#77bcb1" if accessory else "#b0c2ca",
                    outline=color,
                    width=2,
                )
        else:
            # Fill the mesh cross-section by scanline parity, including inner rings.
            for y in range(image.height):
                xcross = sorted(
                    x0 + (y + 0.5 - y0) * (x1 - x0) / (y1 - y0)
                    for (x0, y0), (x1, y1) in lines
                    if min(y0, y1) <= y + 0.5 < max(y0, y1)
                )
                for x0, x1 in zip(xcross[::2], xcross[1::2]):
                    draw.line(
                        (x0, y, x1, y), fill="#82c7ba" if accessory else "#becbd1"
                    )
            for line in lines:
                draw.line(line, fill=color, width=2)
    for text, z, y in [
        ("Opening", loop[:, 2].mean(), loop[:, 1].max()),
        ("Rear", back[:, 2].mean(), back[:, 1].max()),
    ]:
        x0, y0 = pix(z, y)
        draw.line((x0, y0, x0, y0 - 42), fill="#9e542a", width=2)
        draw.text((x0, y0 - 44), text, anchor="ms", font=font(17), fill="#813f1d")
    surface = cavity["surfaces"]["back"]
    status = surface["status"]
    caption = "Rear depth measured across cameras"
    if status == "inferred":
        lo, hi = np.array(surface["depth_interval_m"]) * 1000
        caption = f"Rear depth inferred  {lo:.0f}–{hi:.0f} mm"
    draw.text((34, 382), caption, font=font(20), fill="#273c48")
    if cavity["accessory_ids"]:
        draw.text(
            (34, 415), "Teal   Fixed internal accessory", font=font(17), fill="#22655d"
        )
    return image


def pack(root, review):
    """Keep packaged file references relative to their owning JSON documents."""
    paths = [
        p
        for folder in ("structure", "interaction", "observations", "physics")
        for p in (root / folder).rglob("*")
        if p.is_file()
    ]
    paths += [root / "physics.pipeline.json", root / "physics.usdcraft.json"]
    paths += list((root / "sam3d/consensus-seed42").glob("*.glb"))
    paths += list((root / "conditions/frames").glob("*.png"))
    paths += list(review.rglob("*.png"))
    paths += list((root / "inspect").glob("*.json"))
    paths += list((root / "inspect/cross_camera_calibration").glob("*.json"))
    paths += list((root / "inspect/timestamps").glob("*.csv"))

    documents = {
        hashlib.sha256(p.read_bytes()).hexdigest(): p
        for p in paths
        if p.suffix == ".json"
    }

    @lru_cache(None)
    def document(path):
        original = read(path)
        portable = local(original, path.parent)
        if original == portable:
            return path.read_bytes()
        return (json.dumps(portable, indent=2, ensure_ascii=False) + "\n").encode()

    def local(value, parent):
        if isinstance(value, dict):
            return {k: local(v, parent) for k, v in value.items()}
        if isinstance(value, list):
            return [local(v, parent) for v in value]
        if isinstance(value, str):
            if value in documents:
                return hashlib.sha256(document(documents[value])).hexdigest()
            if value.startswith(str(root) + "/"):
                return os.path.relpath(value, parent)
            prefix, sep, path = value.partition("=")
            if sep and path.startswith(str(root) + "/"):
                return prefix + sep + os.path.relpath(path, parent)
        return value

    tmp = review / "asset.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for path in sorted(set(paths)):
            arc = str(path.relative_to(root))
            if path.suffix == ".json":
                archive.writestr(arc, document(path))
            else:
                archive.write(path, arc)
    tmp.replace(review / "asset.zip")


def review(root):
    obs = read(root / "observations/observations.json")
    h = Housing(EpisodeViews(root / "inspect"), obs["corners"])
    ref = obs.get("interior_frame", (obs.get("interior_frames") or [obs["rest"]])[0])
    scene_path = (
        root
        / "structure"
        / ("structured_surface.glb" if ref == obs["rest"] else "observed_open.glb")
    )
    meshes = open_scene(scene_path)
    evidence = read(root / "structure/interior_evidence.json")
    out = root / "review"
    out.mkdir(exist_ok=True)
    for i, cavity in enumerate(c for c in evidence if "opening_asset_m" in c):
        target = out if i == 0 else out / f"cavity-{i + 1}"
        target.mkdir(exist_ok=True)
        candidates = {
            r["camera"]
            for r in cavity["views"]
            if (
                root
                / "structure/evidence"
                / f"{r['camera']}-{h.views.index(r['camera'], ref)[0]:06}.png"
            ).is_file()
        }
        opening = np.array(cavity["opening_asset_m"])
        camera = max(
            sorted(candidates),
            key=lambda c: cv2.contourArea(h.project(c, opening).astype("float32")),
        )
        index, _ = h.views.index(camera, ref)
        photo = Image.open(
            root / f"structure/evidence/{camera}-{index:06}.png"
        ).convert("RGB")
        coords = h.project(camera, opening)
        center = (coords.min(0) + coords.max(0)) / 2
        width = max(
            np.ptp(coords[:, 0]) * 1.70, np.ptp(coords[:, 1]) * 800 / 456 * 1.70
        )
        size = (800, 456)
        origin = np.floor(center - np.array([width, width * 456 / 800]) / 2)
        crop = photo.transform(
            size,
            Image.Transform.AFFINE,
            (width / 800, 0, origin[0], 0, width / 800, origin[1]),
            Image.Resampling.BICUBIC,
        )
        same = render(meshes, h, camera, origin, size, 800 / width)
        # Apply the same observed-open pose to the exported convex pieces.
        scene = trimesh.load_scene(scene_path, process=False)
        pieces = []
        for name in meshes:
            matrix, _ = scene.graph[name]
            for p in sorted(
                (root / "interaction/collision/parts" / name).glob("convex-*.obj")
            ):
                piece = trimesh.load_mesh(p, process=False)
                piece.apply_transform(matrix)
                pieces.append((name, piece))
        if not pieces:
            raise ValueError("Missing exported convex geometry")
        panels = [
            (crop, "01   Open-state RGB", f"{camera}  /  frame {index}", "open-rgb"),
            (
                same,
                "02   Textured reconstruction",
                "Same calibrated camera and crop",
                "same-view",
            ),
            (
                section(meshes.items(), h, cavity, False),
                "03   Visual mesh section",
                "Vertical cut through opening center",
                "visual-section",
            ),
            (
                section(pieces, h, cavity, True),
                "04   Collision geometry section",
                "Exported convex collision pieces",
                "collision-section",
            ),
        ]
        sheet = Image.new("RGB", (1630, 1070), "#ffffff")
        d = ImageDraw.Draw(sheet)
        for k, (im, title, sub, name) in enumerate(panels):
            im.save(target / (name + ".png"))
            x = 10 + (k % 2) * 810
            y = 10 + (k // 2) * 530
            d.text((x, y), title, fill="#152b39", font=font(24))
            d.text((x, y + 32), sub, fill="#455b66", font=font(17))
            sheet.paste(im, (x, y + 60))
        sheet.save(target / "comparison.png")
    pack(root, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    review(parser.parse_args().output.resolve())
