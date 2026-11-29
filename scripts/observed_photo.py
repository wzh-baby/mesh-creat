"""Photograph calibrated articulated solids in their observed joint poses."""

import json

import cv2
import numpy as np
import trimesh
from articulation_geometry import pose
from check_camera_frames import camera, read_timestamps
from photo_bake import View, bake_part
from photo_views import conservative_support, landmarks, register_frame
from PIL import Image
from tracking_spec import FIXED_CAMERAS


def surface_tags(mesh, name, housing, interiors):
    tags = np.full(len(mesh.faces), "", dtype=object)
    for cavity in interiors:
        if "opening_asset_m" not in cavity:
            continue
        lo, hi = np.array(cavity["bounds"]) * housing.size
        p = mesh.triangles_center
        inside = (
            (p >= lo - 0.001)
            & (p <= hi + 0.001)
            & (p > 0.0001)
            & (p < housing.size - 0.0001)
        ).all(axis=1)
        if name in cavity.get("accessory_ids", []):
            tags[:] = cavity["id"] + "/" + name
        elif name == "body":
            tags[inside] = cavity["id"] + "/interior"
            for ax in range(3):
                for sign, side in [(1, lo), (-1, hi)]:
                    on = (
                        inside
                        & (abs(p[:, ax] - side[ax]) < 0.001)
                        & (mesh.face_normals[:, ax] * sign > 0.9)
                    )
                    tags[on] = f"{cavity['id']}/{'xyz'[ax]}{'-' if sign == 1 else '+'}"
    return tags


def fixed_observation(h, parts, record, regions, owners, poses, unknown, bounds):
    cam = record["camera"]
    k, d, rv, t = h.views.cameras[cam]
    rotation = cv2.Rodrigues(rv)[0]
    mat = np.eye(4)
    mat[:3, :3] = rotation @ h.rotation
    mat[:3, 3] = rotation @ h.translation + t
    image = cv2.cvtColor(cv2.imread(record["rgb"]), cv2.COLOR_BGR2RGB)
    maps = cv2.initUndistortRectifyMap(k, d, None, k, image.shape[1::-1], cv2.CV_32FC1)
    view = View(
        cam, record["frame"], cv2.remap(image, *maps, cv2.INTER_LINEAR), k, mat, poses
    )
    valid = cv2.remap(np.full(image.shape[:2], 255, np.uint8), *maps, cv2.INTER_LINEAR)
    valid[valid < 255] = 0
    masks = {}
    for row in regions:
        mask = cv2.imread(row["mask"], 0)
        if mask is None or mask.shape != valid.shape:
            raise ValueError(f"Invalid region mask {row['mask']}")
        mask = cv2.remap(mask, *maps, cv2.INTER_NEAREST) > 127
        if row.get("exclude"):
            valid[mask] = 0
        else:
            name = owners[row["label"]]
            if name != row["label"]:
                view.components.setdefault(name, []).append(
                    (bounds[row["label"]], mask)
                )
            if name not in masks:
                masks[name] = np.zeros_like(valid)
            masks[name][mask] = 255
    kernel = np.ones((3, 3), np.uint8)
    view.valid["*"] = cv2.erode(valid, kernel)
    for name in parts:
        allowed = (
            np.full_like(valid, 255)
            if name == "body" or name not in masks
            else masks[name].copy()
        )
        for other, mask in masks.items():
            if other != name and other != "body":
                allowed[mask != 0] = 0
        if name in unknown:
            allowed[:] = 0
        view.valid[name] = cv2.erode(allowed, kernel)
    view.prepare(parts)
    return view


def wrist_views(h, refs, fixed, parts):
    episode = h.views
    calibration = json.loads((episode.base / "calibration.json").read_text())
    result, log = [], []
    banks = {}
    for cam, stream in episode.audit["streams"].items():
        if (
            cam in FIXED_CAMERAS
            or cam not in calibration
            or "rgb" not in calibration[cam]
        ):
            continue
        if not stream.get("frame_timestamp_count_match"):
            continue
        ts = read_timestamps(episode.base, cam)
        if np.any(np.diff(ts) <= 0):
            continue
        k, d, _ = camera(calibration, cam)
        requests = {}
        for ref in sorted(refs):
            t = episode.times[episode.reference][ref]
            idx = int(np.argmin(abs(ts - t)))
            if abs(ts[idx] - t) <= episode.tolerance_ms:
                requests[idx] = (ref, True)
                for delta_ms in (-1800, -450, 450, 1800):
                    near = int(
                        np.clip(np.searchsorted(ts, t + delta_ms), 0, len(ts) - 1)
                    )
                    requests.setdefault(near, (ref, False))
        cap = cv2.VideoCapture(stream["video"])
        try:
            for i in range(max(requests, default=-1) + 1):
                if not cap.grab():
                    break
                if i not in requests:
                    continue
                ref, synchronized = requests[i]
                ok, im = cap.retrieve()
                if not ok:
                    continue
                im = cv2.undistort(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), k, d)
                sources = fixed[ref]
                key = (ref, synchronized)
                if key not in banks:
                    bank = []
                    for v in sources:
                        trusted = np.zeros_like(v.owner, dtype=bool)
                        for ni, name in enumerate(v.names):
                            if synchronized or name == "body":
                                trusted |= (v.owner == ni) & (v.valid[name] != 0)
                        bank.append(landmarks(v, trusted & (v.valid["*"] != 0)))
                    banks[key] = bank
                fit = register_frame(im, k, banks[key])
                report = {
                    "camera": cam,
                    "frame": i,
                    "reference_frame": ref,
                    "status": "insufficient_pose_evidence",
                }
                if fit is not None:
                    mat, support, checks = fit
                    view = View(cam, i, im, k, mat, sources[0].poses, {"*": support})
                    view.prepare(parts)
                    if not synchronized:
                        view.valid["*"][view.owner != view.names.index("body")] = 0
                    conservative_support(view, sources, parts)
                    report.update(
                        checks,
                        status="verified"
                        if view.valid["*"].any()
                        else "no_confirmed_pixels",
                    )
                    if view.valid["*"].any():
                        result.append(view)
                log.append(report)
        finally:
            cap.release()
    return result, log


def photographic_palette(mesh, tags, name, views):
    """Use registered color medians for surfaces with sparse or missing pixels."""
    points, normals = mesh.triangles_center, mesh.face_normals
    groups = tags.copy()
    major = np.argmax(abs(normals), axis=1)
    exterior = groups == ""
    for axis in range(3):
        for sign in (-1, 1):
            select = exterior & (major == axis) & (normals[:, axis] * sign > 0)
            groups[select] = f"outer/{axis}/{sign}"
    samples, faces = [], []
    for view in views:
        score, rgb, _ = view.samples(points, normals, name)
        valid = score > 0
        samples.extend(rgb[valid])
        faces.extend(groups[valid])
    samples = np.asarray(samples).reshape(-1, 3)
    faces = np.asarray(faces, dtype=str)
    exterior_samples = samples[np.char.startswith(faces, "outer/")]
    neutral = np.array([154, 155, 151])
    outer_color = np.median(exterior_samples, axis=0) if len(exterior_samples) else neutral
    colors = np.zeros((len(points), 3), dtype="uint8")
    for group in np.unique(groups):
        seen = samples[faces == group]
        if not len(seen) and not group.startswith("outer/"):
            # An obscured cavity wall inherits color from visible walls of
            # the same cavity. Keep the frame and its printed details out.
            seen = samples[np.char.startswith(faces, group.split("/")[0] + "/")]
        colors[groups == group] = np.median(seen, axis=0) if len(seen) else outer_color
    return colors


def texture_scene(
    h,
    solids,
    frames,
    rest,
    opened,
    joints,
    motions,
    out,
    masks,
    owners,
    definitions,
    open_refs,
    interiors,
):
    refs = {rest, *open_refs}
    parts = {}
    for name, g in solids.items():
        verts, faces = trimesh.remesh.subdivide_to_size(
            g.vertices, g.faces, max_edge=0.045, max_iter=5
        )
        parts[name] = trimesh.Trimesh(verts, faces, process=False)
    bounds = {p["id"]: np.asarray(p["bounds"]) * h.size for p in definitions}
    by_ref = {}
    for ref in sorted(refs):
        poses, unknown = {"body": np.eye(4)}, set()
        for j in joints:
            name = j["child"]
            m = motions[name]
            positions = dict(zip(m["reference_frames"], m["positions"], strict=True))
            if ref != rest and ref not in positions and j["type"] != "fixed":
                unknown.add(name)
            poses[name] = poses[j["parent"]] @ pose(j, positions.get(ref, 0.0))
        by_ref[ref] = [
            fixed_observation(
                h, parts, row, masks[cam, r], owners, poses, unknown, bounds
            )
            for (cam, r), row in frames.items()
            if r == ref
        ]
    for view in by_ref[rest]:
        # Prefer the reference appearance of moving parts when both rest and
        # displaced observations see the surface at comparable pixel density.
        view.rest_state = True
        view.priority = {j["child"]: 1.7 for j in joints if j["type"] != "fixed"}
    views = [v for group in by_ref.values() for v in group]
    wrists, log = wrist_views(h, refs, by_ref, parts)
    views.extend(wrists)
    (out / "photo_registration.json").write_text(json.dumps(log, indent=2) + "\n")
    charts = {}
    reports = {}
    for name, g in parts.items():
        tags = surface_tags(g, name, h, interiors)
        palette = photographic_palette(g, tags, name, views)

        def fallback(tri, bary, points, palette=palette):
            return np.c_[palette[tri], np.full(len(tri), 255, "uint8")], np.zeros(len(tri), bool)

        size = int(
            np.clip(
                1024 * np.sqrt(g.area / max(p.area for p in parts.values())), 256, 1024
            )
        )
        uv, im, report, tri, area, direct, _ = bake_part(
            name,
            g,
            views,
            size,
            fallback,
            continuous_planes=True,
            hidden_at_rest=(tags != "") if len(refs) > 1 else None,
            preserve_inferred_fallback=True,
        )
        report["cavity_surface_photo_fraction"] = {
            s: float(
                area[direct & (tags[tri] == s)].sum()
                / (g.area_faces[tags == s].sum() / g.area)
            )
            for s in set(tags) - {""}
        }
        report["sam3d_color_area_fraction"] = report["source_area_fraction"]
        report["completion_policy"] = "low-frequency color from registered observations"
        charts[name] = uv, im
        reports[name] = report
    # One shared texture keeps historical GLB and external PNG consumers in sync.
    w = max(im.width for _, im in charts.values())
    height = sum(im.height for _, im in charts.values())
    atlas = Image.new("RGB", (w, height))
    y = 0
    outputs = {}
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=atlas, roughnessFactor=0.65, metallicFactor=0
    )
    for name, (uv, im) in charts.items():
        atlas.paste(im, (0, y))
        uv = uv.copy()
        uv[:, :, 0] *= im.width / w
        uv[:, :, 1] = (height - y - im.height + uv[:, :, 1] * im.height) / height
        g = parts[name]
        outputs[name] = trimesh.Trimesh(
            g.triangles.reshape(-1, 3),
            np.arange(g.faces.size).reshape(-1, 3),
            visual=trimesh.visual.TextureVisuals(uv=uv.reshape(-1, 2), material=mat),
            process=False,
        )
        y += im.height
    atlas.save(out / "base_color.png")
    return outputs, reports
