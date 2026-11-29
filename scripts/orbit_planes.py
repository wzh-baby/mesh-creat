"""Carve empty space in front of a planar patch visible in registered RGB views."""

import cv2
import numpy as np
from scipy.optimize import minimize


def fit_plane(root, index, spec, views, local):
    rows = []
    for view in views:
        if not any(a <= view.frame <= b for a, b in spec["frame_ranges"]):
            continue
        mask = cv2.imread(
            str(root / "plane_masks" / str(index) / f"{view.frame:06}.png"), 0
        )
        mask = (
            cv2.resize(mask, view.image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
            > 0
        )
        mask &= view.valid["*"] > 0
        if mask.mean() < 0.02:
            continue
        signed = cv2.distanceTransform(
            mask.astype("uint8"), 2, 3
        ) - cv2.distanceTransform((~mask).astype("uint8"), 2, 3)
        rows.append((view, signed))
    if len(rows) < 4:
        raise ValueError(f"Insufficient visible masks for {spec['name']}")
    references = rows[:: max(1, len(rows) // 12)]
    samples = []
    for view, sd in references:
        edge = np.argwhere((sd > 0) & (sd < 2.1))
        xy = edge[:: max(1, len(edge) // 120), ::-1]
        rays = (
            np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(view.K).T
        ) @ view.camera_from_asset[:3, :3]
        samples.append((np.linalg.inv(view.camera_from_asset)[:3, 3], rays))
    base = np.array([0.0, 0.0, 1.0])
    slopes = np.eye(3)[:2]
    if spec.get("orientation") == "upright":
        view = next(v for v, _ in rows if v.frame == spec["reference_frame"])
        base = np.linalg.inv(view.camera_from_asset)[:3, 3] - np.median(local, axis=0)
        base[2] = 0
        base /= np.linalg.norm(base)
        slopes = np.stack([np.cross([0, 0, 1], base), [0, 0, 1]])
    low, high = np.percentile(local @ base, [1, 99])
    span = high - low

    def score(params):
        normal = base - params[:2] @ slopes
        origin = low + params[2] * span
        loss = []
        for i, (cam, rays) in enumerate(samples):
            denom = rays @ normal
            if np.max(denom) > -1e-6:
                return 1e4
            pts = cam + rays * ((origin - cam @ normal) / denom)[:, None]
            for j in {(i + 3) % len(samples), (i + len(samples) // 2) % len(samples)}:
                v, sd = references[j]
                xy, _ = v.coords(pts, "object")
                distance = cv2.remap(
                    sd,
                    xy[:, None].astype("float32"),
                    None,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                ).ravel()
                loss.append(np.minimum(np.maximum(-distance, 0), 32).mean())
        return np.mean(loss)

    fit = minimize(
        score,
        [0.0, 0.0, 0.48],
        method="Powell",
        bounds=[(-0.65, 0.65), (-0.65, 0.65), (-0.08, 1.08)],
        options={"xtol": 0.001, "ftol": 0.0003},
    )
    if not fit.success or fit.fun > 6.0:
        raise ValueError(
            f"Inconsistent multi-view planar patch {spec['name']}: {fit.fun:.2f} px"
        )
    normal = base - fit.x[:2] @ slopes
    offset = low + fit.x[2] * span
    allowance = float(spec.get("curvature_allowance_fraction", 0.0)) * span
    if not np.isfinite(allowance) or allowance < 0:
        raise ValueError("Invalid surface curvature allowance")
    return (
        rows,
        normal,
        offset + allowance,
        dict(
            name=spec["name"],
            views=len(rows),
            normal=normal.tolist(),
            offset_sfm_units=offset,
            curvature_allowance_sfm_units=allowance,
            mean_truncated_contour_error_px=float(fit.fun),
        ),
    )


def carve(points, planes, pitch):
    result = np.full(len(points), np.inf)
    for rows, normal, offset, _ in planes:
        # Require multiple independent foreground views. Erosion protects mask edges.
        visible = np.zeros(len(points), np.int16)
        for v, sd in rows[::2]:
            uv, z = v.coords(points, "object")
            x, y = np.rint(uv).astype(int).T
            ok = (x >= 0) & (x < sd.shape[1]) & (y >= 0) & (y < sd.shape[0]) & (z > 0)
            visible[ok] += sd[y[ok], x[ok]] > 1.5
        signed = (offset - points @ normal) / pitch + 1.0
        result = np.minimum(result, np.where(visible >= 3, signed, np.inf))
    return result


def panel_texture(root, mesh, uv, image, views, specs):
    """Project a coherent observed photograph across UV seams on each visible panel."""
    from photo_bake import raster
    from PIL import Image

    size = image.width
    faces = np.arange(len(mesh.faces) * 3).reshape(-1, 3)
    ids, _, w = raster(
        uv.reshape(-1, 2) * [size, -size] + [-0.5, size - 0.5],
        np.ones(faces.size),
        faces,
        (size, size),
    )
    covered = ids >= 0
    idx = ids[covered]
    xyz = np.einsum("ij,ijk->ik", w[covered], mesh.triangles[idx])
    palette = np.array(image.convert("RGB"))
    colors = palette[covered].astype(float)
    rows = []
    for i, spec in enumerate(specs):
        for frame in spec.get("appearance_frames", []):
            view = next((v for v in views if v.frame == frame), None)
            if view is None:
                continue
            if not hasattr(view, "depth"):
                view.prepare({"object": mesh})
            mask = cv2.imread(str(root / "plane_masks" / str(i) / f"{frame:06}.png"), 0)
            mask = cv2.resize(
                mask, view.image.shape[1::-1], interpolation=cv2.INTER_NEAREST
            )
            margin = cv2.distanceTransform((mask > 0).astype("uint8"), 2, 3)
            xy, z = view.coords(xyz, "object")
            x, y = np.rint(xy).astype(int).T
            ok = (
                (x >= 0)
                & (x < mask.shape[1])
                & (y >= 0)
                & (y < mask.shape[0])
                & (z > 0)
            )
            rgb = cv2.cvtColor(
                cv2.imread(str(root / "frames" / view.camera)), cv2.COLOR_BGR2RGB
            )
            k = np.flatnonzero(ok)
            delta = z[k] - view.depth[y[k], x[k]]
            alpha = np.clip(margin[y[k], x[k]] / 3, 0, 1) * np.clip(
                1 - np.abs(delta) / (0.015 * mesh.extents.max()), 0, 1
            )
            k1 = k[alpha > 0]
            mixing = alpha[alpha > 0, None]
            for batch in np.array_split(np.arange(len(k1)), 1 + len(k1) // 20000):
                if not len(batch):
                    continue
                pixels = (xy[k1[batch]] + 0.5) * np.array(rgb.shape[1::-1]) / np.array(
                    mask.shape[::-1]
                ) - 0.5
                sample = cv2.remap(
                    rgb, pixels[:, None].astype("float32"), None, cv2.INTER_LINEAR
                )[:, 0]
                colors[k1[batch]] += mixing[batch] * (sample - colors[k1[batch]])
            rows.append(dict(panel=spec["name"], frame=frame, projected_texels=len(k1)))
    palette[covered] = np.clip(colors, 0, 255).astype(np.uint8)
    return Image.fromarray(palette), rows
