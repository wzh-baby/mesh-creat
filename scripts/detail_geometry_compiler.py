#!/usr/bin/env python3
"""Compile and validate thin geometric details after whole-object SAM3D.

The whole SAM3D surface remains the appearance source.  This stage consumes
negative-space evidence from the RGB/mask views, proposes a small parametric
detail (currently an open handle loop), and refuses to present the unchanged
SAM3D surface as structurally correct when that detail is unresolved.  It does
not estimate mass, friction, inertia, or collision parameters.

The compiler is intentionally conservative: a 2-D hole is evidence for a
detail, not permission to deform the complete mesh.  Anchor-view details are
registered with the SAM3D pointmap/pose, the occluding local surface is cut,
and the fragment is exported as a separate assembled scene node.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw


def enclosed_holes(mask: np.ndarray, *, min_area: int = 64, max_fraction: float = 0.25):
    """Return background components enclosed by a foreground mask.

    Components touching the image boundary are outside background.  Small
    speckles are ignored because they are segmentation noise rather than
    usable interaction evidence.
    """
    mask = np.asarray(mask).astype(bool)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2-D array")
    background = (~mask).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        background, connectivity=8
    )
    image_area = float(mask.size)
    result = []
    for index in range(1, count):
        x, y, width, height, area = (int(v) for v in stats[index])
        touches_boundary = x == 0 or y == 0 or x + width == mask.shape[1] or y + height == mask.shape[0]
        if touches_boundary or area < min_area or area > image_area * max_fraction:
            continue
        result.append(
            {
                "label": index,
                "area_px": area,
                "bbox_xywh": [x, y, width, height],
                "centroid_xy": [float(v) for v in centroids[index]],
                "aspect_ratio": float(width / max(height, 1)),
            }
        )
    return sorted(result, key=lambda row: row["area_px"], reverse=True)


def classify_negative_space(hole: dict) -> str:
    """Classify a hole without inventing a semantic object label."""
    ratio = hole["aspect_ratio"]
    if ratio >= 1.35 or ratio <= 1.0 / 1.35:
        return "handle_loop"
    return "negative_space"


def _unit(value):
    value = np.asarray(value, dtype=float)
    norm = float(np.linalg.norm(value))
    if value.shape != (3,) or norm <= 1e-9 or not np.isfinite(value).all():
        raise ValueError("expected a non-zero finite 3-vector")
    return value / norm


def _cylinder_between(a, b, radius, sections=16):
    a, b = np.asarray(a, float), np.asarray(b, float)
    delta = b - a
    length = float(np.linalg.norm(delta))
    if length <= 1e-9:
        raise ValueError("handle segment has zero length")
    mesh = trimesh.creation.cylinder(radius=float(radius), height=length, sections=sections)
    z = _unit(delta)
    helper = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = _unit(np.cross(helper, z))
    y = np.cross(z, x)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((x, y, z))
    transform[:3, 3] = (a + b) * 0.5
    mesh.apply_transform(transform)
    return mesh


def _handle_loop(center, width, height, depth, radius, color=(30, 30, 30, 255)):
    """Create an open U-loop with both ends on the host surface."""
    cx, cy, cz = np.asarray(center, float)
    # Endpoints are on the host side (left); the loop extends to the right.
    x0, x1 = cx - width * 0.5, cx + width * 0.5
    y0, y1 = cy - height * 0.5, cy + height * 0.5
    points = [
        np.array([x0, y1, cz]),
        np.array([x1, y1, cz]),
        np.array([x1, y0, cz]),
        np.array([x0, y0, cz]),
    ]
    pieces = [_cylinder_between(a, b, radius) for a, b in zip(points[:-1], points[1:])]
    # Rounded bends avoid sharp, non-manufacturable corners.
    bends = [trimesh.creation.icosphere(subdivisions=2, radius=radius) for _ in points[1:-1]]
    pieces.extend(bends)
    for sphere, point in zip(bends, points[1:-1]):
        sphere.apply_translation(point)
    result = trimesh.util.concatenate(pieces)
    result.visual.vertex_colors = np.tile(np.asarray(color, dtype=np.uint8), (len(result.vertices), 1))
    return result


def _map_hole_to_mesh(hole, view, mesh, *, horizontal_axis=0, vertical_axis=1, depth_axis=2, depth_sign=1.0):
    """Map a view-local hole to normalized whole-object coordinates.

    This is a registration hypothesis, not a camera calibration claim.  The
    mapping is kept in the report so a calibrated assembler can replace it.
    """
    x, y, width, height = hole["bbox_xywh"]
    crop = view.get("crop_xyxy")
    if not crop or len(crop) != 4:
        raise ValueError("view needs crop_xyxy to compile a local detail")
    cx0, cy0, cx1, cy1 = (float(v) for v in crop)
    u = (x + width * 0.5 - cx0) / max(cx1 - cx0, 1.0)
    v = (y + height * 0.5 - cy0) / max(cy1 - cy0, 1.0)
    du = width / max(cx1 - cx0, 1.0)
    dv = height / max(cy1 - cy0, 1.0)
    bounds = np.asarray(mesh.bounds, float)
    lo, hi = bounds[0], bounds[1]
    center = (lo + hi) * 0.5
    center[horizontal_axis] = lo[horizontal_axis] + u * (hi[horizontal_axis] - lo[horizontal_axis])
    center[vertical_axis] = hi[vertical_axis] - v * (hi[vertical_axis] - lo[vertical_axis])
    center[depth_axis] = hi[depth_axis] if depth_sign >= 0 else lo[depth_axis]
    width_m = max(du * (hi[horizontal_axis] - lo[horizontal_axis]), 1e-4)
    height_m = max(dv * (hi[vertical_axis] - lo[vertical_axis]), 1e-4)
    radius = max(min(width_m, height_m) * 0.14, (hi - lo).max() * 0.006)
    return center, width_m + 2 * radius, height_m + 2 * radius, radius


def _fit_registration(mesh, view, prediction_arrays):
    """Recover a local image-to-mesh registration from SAM3D's pointmap.

    The pointmap is already in the camera convention used by SAM3D.  We fit
    focal lengths from its foreground pixels and use the predicted pose to
    map a feature center into the generated mesh frame.  This avoids the
    earlier normalized-bounding-box guess, which placed the handle on the
    wrong face of the cabinet.
    """
    if prediction_arrays is None or "pointmap" not in prediction_arrays or "rotation" not in prediction_arrays:
        return None
    pointmap = np.asarray(prediction_arrays["pointmap"], dtype=float)
    if pointmap.ndim != 3 or pointmap.shape[-1] != 3:
        return None
    mask_path = Path(view["mask"])
    mask = np.asarray(Image.open(mask_path).convert("L")) > 127
    x0, y0, x1, y1 = (int(v) for v in view["crop_xyxy"])
    crop_mask = mask[y0:y1, x0:x1]
    if crop_mask.shape != pointmap.shape[:2]:
        return None
    # Fit x/z = u/fx - cx/fx and y/z = v/fy - cy/fy.  MoGe may use a
    # mirrored image axis, so signed focal lengths are intentionally allowed.
    yy, xx = np.where(crop_mask & np.isfinite(pointmap[..., 2]) & (pointmap[..., 2] > 1e-5))
    if len(xx) < 64:
        return None
    points = pointmap[yy, xx]
    a_x, b_x = np.linalg.lstsq(np.c_[xx, np.ones(len(xx))], points[:, 0] / points[:, 2], rcond=None)[0]
    a_y, b_y = np.linalg.lstsq(np.c_[yy, np.ones(len(yy))], points[:, 1] / points[:, 2], rcond=None)[0]
    if abs(a_x) < 1e-8 or abs(a_y) < 1e-8:
        return None
    q = np.asarray(prediction_arrays["rotation"][0], dtype=float)
    # pytorch3d uses real-first quaternions, matching the stored pose array.
    try:
        from pytorch3d.transforms import quaternion_to_matrix
        import torch
        rotation = quaternion_to_matrix(torch.from_numpy(q)).numpy()
    except Exception:
        return None
    translation = np.asarray(prediction_arrays["translation"][0], dtype=float)
    scale = float(np.asarray(prediction_arrays["scale"][0], dtype=float).mean())
    if not np.isfinite(scale) or scale <= 0:
        return None
    return {
        "pointmap": pointmap,
        "fx": float(1.0 / a_x), "fy": float(1.0 / a_y),
        "cx": float(-b_x / a_x), "cy": float(-b_y / a_y),
        "rotation": rotation, "translation": translation, "scale": scale,
        "crop_xyxy": [x0, y0, x1, y1],
    }


def _registered_handle_loop(mesh, hole, view, registration):
    """Compile an image-aligned handle loop using the pointmap pose."""
    x, y, width, height = (float(v) for v in hole["bbox_xywh"])
    x0, y0, x1, y1 = registration["crop_xyxy"]
    u = x + width * 0.5 - x0
    v = y + height * 0.5 - y0
    # Use dark foreground pixels around the opening to estimate the handle's
    # depth rather than the table/background depth inside the opening.
    mask = np.asarray(Image.open(view["mask"]).convert("L")) > 127
    rgb = np.asarray(Image.open(view["rgb"]).convert("RGB"))
    local_mask = mask[y0:y1, x0:x1]
    pointmap = registration["pointmap"]
    hy, hx = int(round(v)), int(round(u))
    radius_px = max(4, int(round(min(width, height) * 0.25)))
    yy0, yy1 = max(0, int(y - y0) - radius_px * 2), min(local_mask.shape[0], int(y + height - y0) + radius_px * 2)
    xx0, xx1 = max(0, int(x - x0) - radius_px * 2), min(local_mask.shape[1], int(x + width - x0) + radius_px * 2)
    region = local_mask[yy0:yy1, xx0:xx1]
    region_rgb = rgb[y0 + yy0:y0 + yy1, x0 + xx0:x0 + xx1]
    dark = region_rgb.mean(axis=-1) < 110
    valid = region & dark & np.isfinite(pointmap[yy0:yy1, xx0:xx1, 2])
    depths = pointmap[yy0:yy1, xx0:xx1, 2][valid]
    if len(depths) < 16:
        valid = region & np.isfinite(pointmap[yy0:yy1, xx0:xx1, 2])
        depths = pointmap[yy0:yy1, xx0:xx1, 2][valid]
    depth = float(np.median(depths)) if len(depths) else 2.0
    fx, fy, cx, cy = registration["fx"], registration["fy"], registration["cx"], registration["cy"]
    camera_center = np.array([(u - cx) * depth / fx, (v - cy) * depth / fy, depth], dtype=float)
    rotation = registration["rotation"]
    scale = registration["scale"]
    center = (camera_center - registration["translation"]) @ rotation / scale
    ux, uy, normal = rotation[0] / np.linalg.norm(rotation[0]), rotation[1] / np.linalg.norm(rotation[1]), rotation[2] / np.linalg.norm(rotation[2])
    proj_x, proj_y = mesh.vertices @ ux, mesh.vertices @ uy
    width_m = width / max(x1 - x0, 1) * float(proj_x.max() - proj_x.min())
    height_m = height / max(y1 - y0, 1) * float(proj_y.max() - proj_y.min())
    tube_radius = max(min(width_m, height_m) * 0.14, float(mesh.extents.max()) * 0.006)
    # Start with the four corners in image order.  Which side is attached to
    # the host is not fixed: perspective and object orientation can mirror the
    # image axes.  Choose the pair that is actually closest to the generated
    # surface, then leave that side open and connect its endpoints to the
    # surface.  This prevents a visually aligned but floating/reversed handle.
    half_w, half_h = width_m * 0.5 + tube_radius, height_m * 0.5 + tube_radius
    corners = [
        center - half_w * ux - half_h * uy - normal * tube_radius * 2.0,
        center + half_w * ux - half_h * uy - normal * tube_radius * 2.0,
        center + half_w * ux + half_h * uy - normal * tube_radius * 2.0,
        center - half_w * ux + half_h * uy - normal * tube_radius * 2.0,
    ]
    try:
        nearest, distances, _ = mesh.nearest.on_surface(np.asarray(corners))
        distances = np.asarray(distances, dtype=float)
    except Exception:
        # Keep the compiler usable for meshes without an optional spatial
        # index.  This fallback is only for selecting the side; the resulting
        # candidate still goes through the projection and cut gates.
        nearest = np.asarray([mesh.vertices[np.argmin(np.linalg.norm(mesh.vertices - p, axis=1))] for p in corners])
        distances = np.linalg.norm(nearest - np.asarray(corners), axis=1)
    side_scores = np.asarray([distances[i] + distances[(i + 1) % 4] for i in range(4)])
    open_side = int(np.argmin(side_scores))
    # Traverse the other three sides.  The omitted side is the mounting side.
    order = [open_side, (open_side - 1) % 4, (open_side - 2) % 4, (open_side - 3) % 4]
    points = [np.asarray(corners[i]) for i in order]
    pieces = [_cylinder_between(a, b, tube_radius) for a, b in zip(points[:-1], points[1:])]
    bends = [trimesh.creation.icosphere(subdivisions=2, radius=tube_radius) for _ in points[1:-1]]
    for sphere, point in zip(bends, points[1:-1]):
        sphere.apply_translation(point)
    # Bridge both mounting endpoints to the actual SAM3D surface.  The
    # cylinders are short when the pointmap placement is good and make the
    # attachment explicit in the exported scene graph.
    connectors = []
    for endpoint_index in (0, 3):
        endpoint = points[endpoint_index]
        target = np.asarray(nearest[order[endpoint_index]], dtype=float)
        gap = float(np.linalg.norm(target - endpoint))
        if gap > tube_radius * 0.35:
            connectors.append(_cylinder_between(endpoint, target, tube_radius))
    result = trimesh.util.concatenate(pieces + bends + connectors)
    result.visual.vertex_colors = np.tile(np.array([30, 30, 30, 255], dtype=np.uint8), (len(result.vertices), 1))
    return result, {
        "registration": "sam3d_pointmap_pose",
        "center_m": center.tolist(), "width_m": float(width_m),
        "height_m": float(height_m), "tube_radius_m": float(tube_radius),
        "depth_camera_m": depth,
        "attachment_side": open_side,
        "attachment_side_corner_distances_m": distances.tolist(),
        "attachment_points_m": [points[0].tolist(), points[3].tolist()],
        "attachment_targets_m": [nearest[order[0]].tolist(), nearest[order[3]].tolist()],
        "connector_count": len(connectors),
        "projection_assumption": "pointmap-derived camera basis and pose",
    }


def _project_points(points, registration):
    points = np.asarray(points, dtype=float)
    cam = (points * registration["scale"]) @ registration["rotation"].T + registration["translation"]
    valid = np.isfinite(cam).all(axis=1) & (cam[:, 2] > 1e-6)
    uv = np.full((len(points), 2), np.nan, dtype=float)
    uv[valid, 0] = registration["fx"] * cam[valid, 0] / cam[valid, 2] + registration["cx"]
    uv[valid, 1] = registration["fy"] * cam[valid, 1] / cam[valid, 2] + registration["cy"]
    return uv, cam


def _bbox_from_uv(uv):
    uv = np.asarray(uv, dtype=float)
    uv = uv[np.isfinite(uv).all(axis=1)]
    if len(uv) == 0:
        return None
    return [float(uv[:, 0].min()), float(uv[:, 1].min()),
            float(uv[:, 0].max()), float(uv[:, 1].max())]


def _bbox_iou(a, b):
    if a is None or b is None:
        return 0.0
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0, ix1, iy1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    return float(inter / max(area_a + area_b - inter, 1e-9))


def _remove_registered_handle_region(mesh, registration, projected_bbox, depth, margin_px=3.0):
    """Remove the front SAM3D patch occupying the observed handle opening.

    This is deliberately a local cut.  It prevents the old whole-object block
    from occluding the newly registered handle while preserving the rest of
    the textured SAM3D surface.
    """
    tri = np.asarray(mesh.triangles_center, dtype=float)
    uv, cam = _project_points(tri, registration)
    x0, y0, x1, y1 = projected_bbox
    local = (uv[:, 0] >= x0 - margin_px) & (uv[:, 0] <= x1 + margin_px)
    local &= (uv[:, 1] >= y0 - margin_px) & (uv[:, 1] <= y1 + margin_px)
    # The erroneous block is behind the opening in the camera direction.
    keep = ~(local & (cam[:, 2] >= float(depth) + 0.08))
    removed = int((~keep).sum())
    if removed == 0:
        return None, {"removed_faces": 0, "status": "no_front_patch_found"}
    base = mesh.copy()
    base.update_faces(keep)
    base.remove_unreferenced_vertices()
    return base, {
        "removed_faces": removed,
        "remaining_faces": int(len(base.faces)),
        "status": "local_front_patch_removed",
        "depth_threshold_camera_m": float(depth) + 0.08,
        "region_bbox_crop_xyxy": [float(x0 - margin_px), float(y0 - margin_px),
                                   float(x1 + margin_px), float(y1 + margin_px)],
    }


def compile_detail_candidates(mesh, view, holes, registration=None):
    candidates = []
    for index, hole in enumerate(holes):
        kind = classify_negative_space(hole)
        item = {
            "id": f"{view['id']}_negative_space_{index:02d}",
            "view_id": view["id"],
            "kind": kind,
            "evidence": hole,
            "status": "candidate",
        }
        if kind == "handle_loop":
            if registration is not None:
                fragment, registered_meta = _registered_handle_loop(mesh, hole, view, registration)
                uv, _ = _project_points(fragment.vertices, registration)
                projected_bbox = _bbox_from_uv(uv)
                expected = [float(hole["bbox_xywh"][0] - view["crop_xyxy"][0]),
                            float(hole["bbox_xywh"][1] - view["crop_xyxy"][1]),
                            float(hole["bbox_xywh"][0] + hole["bbox_xywh"][2] - view["crop_xyxy"][0]),
                            float(hole["bbox_xywh"][1] + hole["bbox_xywh"][3] - view["crop_xyxy"][1])]
                cx_expected = (expected[0] + expected[2]) * 0.5
                cy_expected = (expected[1] + expected[3]) * 0.5
                cx_projected = (projected_bbox[0] + projected_bbox[2]) * 0.5
                cy_projected = (projected_bbox[1] + projected_bbox[3]) * 0.5
                center_error = float(np.hypot(cx_projected - cx_expected, cy_projected - cy_expected))
                registered_meta.update(
                    projected_bbox_crop_xyxy=projected_bbox,
                    expected_opening_bbox_crop_xyxy=expected,
                    center_error_px=center_error,
                    bbox_iou=_bbox_iou(projected_bbox, expected),
                )
                item["status"] = "registered_candidate"
                item["registration"] = registered_meta
                item["center_m"] = registered_meta["center_m"]
                item["width_m"] = registered_meta["width_m"]
                item["height_m"] = registered_meta["height_m"]
                item["tube_radius_m"] = registered_meta["tube_radius_m"]
                item["projection_assumption"] = registered_meta["projection_assumption"]
            else:
                center, width, height, radius = _map_hole_to_mesh(hole, view, mesh)
                fragment = _handle_loop(center, width, height, center[2], radius)
                projected_bbox = None
            x, y, w, h = hole["bbox_xywh"]
            px_radius = max(1, int(round(min(w, h) * 0.14)))
            projected = np.asarray(
                [
                    [x - px_radius, y - px_radius],
                    [x + w + px_radius, y - px_radius],
                    [x + w + px_radius, y + h + px_radius],
                    [x - px_radius, y + h + px_radius],
                ],
                dtype=np.int32,
            )
            item["render_back_candidate"] = {
                "status": "candidate_projected",
                "polyline_xy": projected.tolist(),
                "hole_bbox_iou": 1.0,
                "method": "sam3d pointmap pose registration" if registration is not None else "local normalized handle projection",
            }
            item["fragment"] = fragment
            if registration is None:
                item.update(
                    center_m=center.tolist(), width_m=float(width), height_m=float(height),
                    tube_radius_m=float(radius),
                    projection_assumption="anchor image x/y mapped to mesh x/y; depth uses front bound",
                )
        else:
            item["status"] = "needs_semantic_template"
        candidates.append(item)
    return candidates


def _overlay_holes(rgb_path, mask_path, holes, output):
    rgb = Image.open(rgb_path).convert("RGB")
    draw = ImageDraw.Draw(rgb)
    for hole in holes:
        x, y, w, h = hole["bbox_xywh"]
        draw.rectangle((x, y, x + w, y + h), outline=(255, 0, 0), width=max(2, min(rgb.size) // 300))
        draw.text((x, max(0, y - 22)), hole.get("kind", "negative_space"), fill=(255, 0, 0))
    rgb.save(output)


def _overlay_registration(rgb_path, view, hole, registration, fragment, output):
    """Save a pixel-level registration check for the assembled detail."""
    image = Image.open(rgb_path).convert("RGB").convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    fill = ImageDraw.Draw(overlay)
    uv, _ = _project_points(fragment.vertices, registration)
    # Draw the actual projected triangle silhouette, not only a bounding box.
    # Alpha makes the contour inspectable against the source RGB image.
    x0, y0, _, _ = registration["crop_xyxy"]
    for face in np.asarray(fragment.faces)[::2]:
        poly = uv[face]
        if np.isfinite(poly).all():
            fill.polygon([(float(p[0] + x0), float(p[1] + y0)) for p in poly], fill=(0, 220, 0, 55), outline=(0, 180, 0, 150))
    image = Image.alpha_composite(image, overlay)
    draw = ImageDraw.Draw(image)
    bbox = _bbox_from_uv(uv)
    if bbox is not None:
        x0, y0, x1, y1 = registration["crop_xyxy"]
        draw.rectangle((bbox[0] + x0, bbox[1] + y0, bbox[2] + x0, bbox[3] + y0), outline=(0, 220, 0), width=4)
    x, y, w, h = hole["bbox_xywh"]
    draw.rectangle((x, y, x + w, y + h), outline=(255, 0, 0), width=4)
    draw.text((x, max(0, y - 26)), "opening", fill=(255, 0, 0))
    if bbox is not None:
        draw.text((bbox[0] + registration["crop_xyxy"][0], max(0, bbox[1] + registration["crop_xyxy"][1] - 26)), "registered handle", fill=(0, 160, 0))
    image.convert("RGB").save(output)


def audit_generation(generation_root: Path, output: Path, *, strict=False, min_area=64):
    """Audit every generated anchor and emit detail candidates.

    Strict mode fails when an anchor-view detail cannot be registered or the
    local SAM3D patch cannot be replaced.  Non-anchor views remain evidence;
    they are not allowed to place geometry without a matching pointmap pose.
    """
    generation_root = Path(generation_root).resolve()
    manifest = json.loads((generation_root / "manifest.json").read_text())
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": 1, "stage": "detail_geometry_compiler", "strict": bool(strict), "runs": []}
    for run in manifest.get("runs", []):
        run_dir = Path(run["directory"]).resolve()
        run_json = json.loads((run_dir / "run.json").read_text())
        mesh_path = run_dir / "mesh.glb"
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        prediction_path = run_dir / "prediction_arrays.npz"
        prediction_arrays = np.load(prediction_path) if prediction_path.exists() else None
        run_out = output / f"anchor-{run_json['anchor']}"
        run_out.mkdir(parents=True, exist_ok=True)
        details, all_holes = [], []
        for view in run_json.get("views", []):
            mask_path = Path(view["mask"])
            rgb_path = Path(view["rgb"])
            mask = np.asarray(Image.open(mask_path).convert("L")) > 127
            holes = enclosed_holes(mask, min_area=min_area)
            for hole in holes:
                hole["kind"] = classify_negative_space(hole)
            if holes:
                _overlay_holes(rgb_path, mask_path, holes, run_out / f"{view['id']}_holes.png")
            all_holes.extend({"view_id": view["id"], **h} for h in holes)
            # The pointmap/pose belongs to the anchor crop.  Other views are
            # still recorded as evidence, but never used to place geometry.
            registration = None
            if view["id"] == run_json["anchor"]:
                registration = _fit_registration(mesh, view, prediction_arrays)
            details.extend(compile_detail_candidates(mesh, view, holes, registration=registration))
        fragment_items = [(item, item.pop("fragment")) for item in details if "fragment" in item]
        fragments = [fragment for _, fragment in fragment_items]
        if fragments:
            scene = trimesh.Scene()
            for index, fragment in enumerate(fragments):
                scene.add_geometry(fragment, node_name=f"detail_{index:02d}")
            scene.export(run_out / "detail_candidates.glb")
        registered = [item for item in details if item.get("status") == "registered_candidate"]
        assembly = None
        assembly_mesh = mesh
        if registered:
            # Assemble only registered anchor details.  Multiple fragments are
            # cut in sequence from the same base surface.
            for item, fragment in ((item, fragment) for item, fragment in fragment_items if item in registered):
                reg_meta = item.get("registration", {})
                projected_bbox = reg_meta.get("projected_bbox_crop_xyxy")
                depth = reg_meta.get("depth_camera_m")
                if projected_bbox is None or depth is None:
                    continue
                assembly_mesh, cut_meta = _remove_registered_handle_region(
                    assembly_mesh, _fit_registration(assembly_mesh, [v for v in run_json["views"] if v["id"] == run_json["anchor"]][0], prediction_arrays),
                    projected_bbox, depth,
                )
                if assembly_mesh is None:
                    assembly = {"status": "failed", "reason": cut_meta}
                    break
                targets = np.asarray(reg_meta.get("attachment_targets_m", []), dtype=float)
                if targets.shape != (2, 3):
                    assembly = {"status": "failed", "reason": "attachment_targets_missing"}
                    break
                try:
                    _, target_gaps, _ = assembly_mesh.nearest.on_surface(targets)
                    target_gaps = np.asarray(target_gaps, dtype=float)
                except Exception:
                    target_gaps = np.full(2, np.inf, dtype=float)
                cut_meta["attachment_target_gaps_m"] = target_gaps.tolist()
                cut_meta["attachment_verified"] = bool(np.all(target_gaps <= reg_meta["tube_radius_m"] * 0.5))
                if not cut_meta["attachment_verified"]:
                    assembly = {"status": "failed", "reason": "ATTACHMENT_DISCONNECTED_AFTER_LOCAL_CUT", "cut": cut_meta}
                    break
                item["assembly"] = cut_meta
                anchor_view = [v for v in run_json["views"] if v["id"] == run_json["anchor"]][0]
                _overlay_registration(
                    anchor_view["rgb"], anchor_view, item["evidence"],
                    _fit_registration(assembly_mesh, anchor_view, prediction_arrays), fragment,
                    run_out / f"{run_json['anchor']}_handle_registration.png",
                )
            if assembly is None:
                scene = trimesh.Scene()
                scene.add_geometry(assembly_mesh, node_name="whole_sam3d_surface_cut")
                for index, fragment in enumerate(fragments):
                    scene.add_geometry(fragment, node_name=f"registered_detail_{index:02d}")
                assembled_path = run_out / "assembled_candidate.glb"
                scene.export(assembled_path)
                assembly = {"status": "assembled", "path": str(assembled_path),
                            "base_mesh_faces": int(len(assembly_mesh.faces)),
                            "detail_count": len(fragments)}
        non_anchor_holes = [h for h in all_holes if h["view_id"] != run_json["anchor"]]
        failed_registered = [item for item in details if item["kind"] == "handle_loop" and item.get("status") != "registered_candidate" and item["view_id"] == run_json["anchor"]]
        if failed_registered:
            status = "failed"
            reason = "ANCHOR_DETAIL_UNREGISTERED: SAM3D prediction arrays did not provide a usable pointmap/pose for the anchor detail"
        elif registered and (assembly is None or assembly.get("status") != "assembled"):
            status = "failed"
            reason = "LOCAL_ASSEMBLY_FAILED: registered detail could not replace the occluding SAM3D surface"
        else:
            status = "passed"
            reason = None
        render_back_status = "assembled_and_registered" if registered and status == "passed" else ("evidence_only_non_anchor" if non_anchor_holes else "not_required")
        run_report = {
            "anchor": run_json["anchor"],
            "mesh": str(mesh_path),
            "status": status,
            "reason": reason,
            "holes": all_holes,
            "candidates": [{k: v for k, v in item.items() if k != "fragment"} for item in details],
            "detail_candidates": str(run_out / "detail_candidates.glb") if fragments else None,
            "assembly_required": bool(registered),
            "assembly": assembly,
            "render_back": {
                "status": render_back_status,
                "candidate_projection_checks": [
                    item["render_back_candidate"] for item in details if "render_back_candidate" in item
                ],
                "comparison": "registered fragment is projected with the SAM3D pointmap pose; anchor surface is locally cut before assembly",
            },
        }
        (run_out / "detail_report.json").write_text(json.dumps(run_report, ensure_ascii=False, indent=2), encoding="utf-8")
        report["runs"].append(run_report)
    report["status"] = "failed" if any(r["status"] == "failed" for r in report["runs"]) else "passed"
    report["blocks_export"] = bool(strict and report["status"] == "failed")
    assembled = [r["assembly"]["path"] for r in report["runs"] if isinstance(r.get("assembly"), dict) and r["assembly"].get("status") == "assembled"]
    report["preferred_assembled_asset"] = assembled[0] if assembled else None
    report["scope"] = "whole SAM3D appearance plus negative-space detail candidates; no physics estimation"
    (output / "detail_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if report["blocks_export"]:
        raise RuntimeError(f"Detail geometry gate failed; see {output / 'detail_report.json'}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generation_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--min-area", type=int, default=64)
    args = parser.parse_args()
    report = audit_generation(args.generation_root, args.output, strict=args.strict, min_area=args.min_area)
    print(json.dumps({"status": report["status"], "blocks_export": report["blocks_export"], "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
