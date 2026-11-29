"""Inspect exports whose recipes supply images but no articulated camera registration."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from bake_asset_photos import source_paint
from fidelity_review import VERDICT, NeedsReview, finish
from observe_articulation import STRING, array, infer, obj
from photo_bake import raster
from PIL import Image, ImageDraw


def render_export(mesh_path, output):
    scene = trimesh.load_scene(mesh_path, process=False)
    meshes = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        meshes.append(scene.geometry[name].copy().apply_transform(transform))
    verts = np.vstack([m.vertices for m in meshes])
    center = (verts.max(0) + verts.min(0)) / 2
    scale = 245 / np.ptp(verts, axis=0).max()
    size = (278, 318)
    panels = []
    paints = [source_paint(mesh) for mesh in meshes]
    for label, order, direction in [
        ("Front", [0, 1, 2], 1),
        ("Side", [2, 1, 0], 1),
        ("Top", [0, 2, 1], 1),
    ]:
        pixels = np.full((*size, 3), 240, "uint8")
        depth = np.full(size, np.inf)
        for mesh, paint in zip(meshes, paints, strict=True):
            relative = (mesh.vertices - center)[:, order] * scale
            xy = relative[:, :2] * [1, -1] + [159, 140]
            ids, d, weights = raster(
                xy, 500 - direction * relative[:, 2], mesh.faces, size
            )
            active = (ids >= 0) & (d < depth)
            color, _ = paint(ids[active], weights[active], None)
            pixels[active] = color[:, :3]
            depth[active] = d[active]
        panel = Image.fromarray(pixels)
        ImageDraw.Draw(panel).text((8, 6), label, fill="#171717")
        panels.append(panel)
    sheet = Image.new("RGB", (318 * len(panels), 278))
    for index, panel in enumerate(panels):
        sheet.paste(panel, (318 * index, 0))
    sheet.save(output)


def photo_sheet(rows, output):
    sampled = np.linspace(0, len(rows) - 1, min(6, len(rows)), dtype=int)
    sheet = Image.new("RGB", (310 * len(sampled), 255), (242, 242, 242))
    for i, index in enumerate(sampled):
        rgb, mask = rows[index]
        with Image.open(rgb) as im:
            photo = im.convert("RGB")
        if mask and Path(mask).is_file():
            im = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
            x, y, w, h = cv2.boundingRect(im)
            if w and h:
                margin = max(8, int(0.15 * max(w, h)))
                photo = photo.crop(
                    (
                        max(0, x - margin),
                        max(0, y - margin),
                        min(photo.width, x + w + margin),
                        min(photo.height, y + h + margin),
                    )
                )
        photo.thumbnail((302, 224), Image.Resampling.LANCZOS)
        sheet.paste(photo, (310 * i + (310 - photo.width) // 2, 0))
        ImageDraw.Draw(sheet).text(
            (310 * i + 4, 232), f"RGB {index + 1} / {Path(rgb).name}", fill="#171717"
        )
    sheet.save(output)


def run(mesh, rows, output, mode, checks):
    output.mkdir(parents=True, exist_ok=True)
    rows = [(rgb, mask) for rgb, mask in rows if rgb and Path(rgb).is_file()]
    report_file = output / "fidelity.json"
    report = {
        "mode": mode,
        "status": "failed",
        "checks": checks,
        "photographs": [str(rgb) for rgb, _ in rows],
    }
    if not rows or any(not item["passed"] for item in checks):
        finish(report_file, report, blocked=True)
    if mode == "evidence":
        finish(report_file, report)
        return
    source, preview = output / "recorded.jpg", output / "export.jpg"
    photo_sheet(rows, source)
    render_export(mesh, preview)
    review = infer(
        output,
        "visual_fidelity",
        [source, preview],
        "Use only the attached RGB and orthographic images. Do not use any tools or files. "
        "Assess the final mesh against the same object's visible proportions, outline, "
        "openings, components, colors, labels and graphics. Respect viewpoint, occlusion and "
        "pose changes. Fail only for a material mismatch shown in the captured images. "
        "List the frame labels implicated and complementary recorded views that constrain a "
        "revision. Record occluded or ambiguous regions as limitations.",
        obj({"verdict": VERDICT, "issues": array(STRING)}),
    )
    finish(report_file, report, review)


def orbit(root, mode):
    evidence = json.loads((root / "surface/evidence.json").read_text())
    rows = [
        (photo, root / "masks" / photo.with_suffix(".png").name)
        for photo in sorted((root / "frames").glob("*.jpg"))
        if int(photo.stem) in evidence["frames"]
    ]
    coverage = evidence["texture"]["photo_area_fraction"]
    run(
        root / "asset/asset.glb",
        rows,
        root / "fidelity",
        mode,
        [
            {
                "name": "registered_photo_coverage",
                "fraction": coverage,
                "passed": coverage >= 0.25,
            },
        ],
    )


def recipe(mesh, config, appearance, output, mode):
    evidence = json.loads(appearance.read_text())
    settings = json.loads(config.read_text())
    rows = settings.get("appearance", {}).get("views")
    if rows is None:
        rows = list(settings.get("views", []))
        for group in settings.get("view_candidates", []):
            rows.extend(group["candidates"])
    photos = [
        (
            config.parent / row["rgb"],
            config.parent / row["mask"] if row.get("mask") else None,
        )
        for row in rows
        if row.get("rgb")
    ]
    fractions = {
        name: v.get("photo_area_fraction", 0)
        for name, v in evidence.get("parts", {}).items()
    }
    run(
        mesh,
        photos,
        output,
        mode,
        [
            {
                "name": "appearance_build",
                "photo_area_fraction": fractions,
                "passed": evidence["status"] == "passed",
            },
        ],
    )


if __name__ == "__main__":
    try:
        recipe(*(Path(p) for p in sys.argv[1:5]), sys.argv[5])
    except NeedsReview as exc:
        sys.exit(str(exc))
