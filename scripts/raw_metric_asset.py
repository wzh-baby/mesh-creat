"""Fit a metric SAM3D mesh to its calibrated support plane, depth and silhouette."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from bake_asset_photos import bake_geometry, prediction_anchor
from hybrid_surface import write_obj
from photo_bake import View, raster
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from tracking_spec import write_json


def observed_points(row, samples):
    """Median only corresponding, appearance-stable pixels in the fixed camera."""
    image = cv2.imread(row["rgb"])
    values = []
    for sample in samples:
        if sample["camera"] == row["camera"]:
            d = np.load(sample["depth"])
            stable = cv2.absdiff(image, cv2.imread(sample["rgb"])).max(axis=2) < 12
            values.append(np.where(stable & (d > 0), d, np.nan))
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        depth = np.nanmedian(values, axis=0)
    k = np.array(row["intrinsics"])
    v, u = np.indices(depth.shape)
    rays = np.stack(
        [(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(depth)], axis=-1
    )
    return depth[..., None] * rays


def support_frame(points, mask):
    x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
    margin = max(20, max(w, h) // 2)
    near = np.zeros_like(mask)
    near[max(0, y - margin) : y + h + margin, max(0, x - margin) : x + w + margin] = (
        True
    )

    def fit_region(region):
        pts = points[region & ~mask & np.isfinite(points[:, :, 2])]
        if len(pts) < 100:
            return None
        pts = pts[:: max(1, len(pts) // 6000)]
        rng = np.random.default_rng(17)
        best = 0
        for _ in range(260):
            tri = pts[rng.choice(len(pts), 3, replace=False)]
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            n /= max(np.linalg.norm(n), 1e-12)
            ok = abs(pts @ n - tri[0] @ n) < 0.003
            if ok.sum() > best:
                best = ok.sum()
                inliers = ok
        if best < 0.2 * len(pts):
            return None
        return pts[inliers]

    cloud = fit_region(near)
    if cloud is None:
        # In clutter, the surface adjacent to the foot can occupy little of the full crop.
        foot = np.zeros_like(mask)
        foot[
            max(0, y + h - max(5, h // 6)) : y + h + max(12, h // 3),
            max(0, x - w // 3) : x + w + w // 3,
        ] = True
        cloud = fit_region(foot)
    if cloud is None:
        raise ValueError(
            "No reliable local support plane around the target or its base"
        )
    center = cloud.mean(axis=0)
    up = np.linalg.svd(cloud - center, full_matrices=False)[2][-1]
    if up @ center > 0:
        up = -up
    xaxis = np.eye(3)[np.argmin(abs(up))]
    side = np.cross(up, xaxis)
    side /= np.linalg.norm(side)
    return np.column_stack([side, np.cross(up, side), up]), float(up @ center)


def fit_mesh(
    mesh, row, points, mask, *, outline_weight=2, height_weight=1400, depth_weight=160
):
    basis, level = support_frame(points, mask)
    y_to_z = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    native = mesh.vertices @ y_to_z.T
    native -= [
        *np.mean([native.min(axis=0)[:2], native.max(axis=0)[:2]], axis=0),
        native[:, 2].min(),
    ]
    orientation = basis.T @ row["_layout_seed"][:3, :3] @ y_to_z.T
    yaw = np.arctan2(
        orientation[1, 0] - orientation[0, 1], orientation[0, 0] + orientation[1, 1]
    )
    core = cv2.erode(mask.astype("uint8"), np.ones((5, 5), "uint8")).astype(bool)
    observed = points[core & np.isfinite(points[:, :, 2])] @ basis
    observed[:, 2] -= level
    if len(observed) < 150:
        raise ValueError("Too few metric object points")
    height = np.percentile(observed[:, 2], 94)
    if height < 0.003:
        raise ValueError("Object height is unresolved above the support plane")
    observed = observed[(observed[:, 2] > -0.003) & (observed[:, 2] < height + 0.004)]
    rng = np.random.default_rng(24)
    cloud = observed[rng.choice(len(observed), min(1400, len(observed)), replace=False)]
    k = np.asarray(row["intrinsics"])
    angles = np.arange(16) * np.pi / 8
    dirs = np.c_[np.cos(angles), np.sin(angles)].T
    contour = max(
        cv2.findContours(
            mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0],
        key=cv2.contourArea,
    )[:, 0]
    outline = (contour @ dirs).max(axis=0)
    pts = native[:: max(1, len(native) // 4500)]
    # Upright height is observable even when the back surface is hidden.
    initial_scale = height / max(native[:, 2].max(), 1e-7)
    mid = np.median(cloud[:, :2], axis=0)
    t = np.r_[np.log([initial_scale] * 3), mid, yaw]

    def rotation(t):
        return Rotation.from_euler("z", t[-1]).as_matrix()

    def world(t):
        return (pts * np.exp(t[:3])) @ rotation(t).T + [*t[3:5], 0]

    for _ in range(4):
        corr = cKDTree(world(t)).query(cloud)[1]

        def residual(param, corr=corr):
            xyz = world(param)
            camera = (xyz + [0, 0, level]) @ basis.T @ k.T
            uv = camera[:, :2] / np.maximum(camera[:, 2:], 1e-6)
            return np.r_[
                ((uv @ dirs).max(axis=0) - outline) * outline_weight,
                ((xyz[corr] - cloud) * depth_weight).ravel(),
                (np.exp(param[2]) * native[:, 2].max() - height) * height_weight,
                (param[0] - param[1]) * 3,
            ]

        t = least_squares(residual, t, loss="soft_l1", f_scale=1, max_nfev=35).x
    scale = np.exp(t[:3])
    vertices = native * scale
    mat = np.eye(4)
    mat[:3, :3] = basis @ rotation(t)
    mat[:3, 3] = basis @ np.r_[t[3:5], level]
    local = (observed - [*t[3:5], 0]) @ rotation(t)
    fitted = trimesh.Trimesh(
        vertices, mesh.faces, visual=mesh.visual.copy(), process=False
    )
    report = {
        "scale_m_per_unit": scale.tolist(),
        "support_to_surface_height_m": height,
        "camera_from_mesh": mat.tolist(),
        "operator": "support_plane_and_silhouette",
        "observed_points": len(local),
    }
    return fitted, mat, report, local


def refine_shallow_surface(mesh, cloud):
    """Fit the upper radial profile when a broad, shallow surface has reliable coverage."""
    size = mesh.extents
    if size[2] > 0.32 * min(size[:2]) or min(size[:2]) / max(size[:2]) < 0.83:
        return False
    heights = mesh.vertices[:, 2]
    radii = np.linalg.norm(mesh.vertices[:, :2], axis=1)
    radius = np.percentile(radii, 99)
    observed_r = np.linalg.norm(cloud[:, :2], axis=1)
    centers = np.linspace(0.06, 0.91, 12) * radius
    residuals, tops = [], []
    for r in centers:
        band = abs(radii - r) < radius * 0.06
        obs = cloud[abs(observed_r - r) < radius * 0.055, 2]
        if len(obs) < 25 or not band.any():
            return False
        top = np.percentile(heights[band], 90)
        tops.append(top)
        residuals.append(np.median(obs) - top)
    if np.ptp(tops) < size[2] * 0.18:
        return False
    correction = np.interp(
        radii, centers, np.clip(residuals, -size[2] * 0.32, size[2] * 0.32)
    )
    vertices = mesh.vertices.copy()
    # Taper to zero at the support to keep the base seated.
    vertices[:, 2] += correction * np.clip(
        heights / np.maximum(np.interp(radii, centers, tops), 0.002), 0, 1
    )
    mesh.vertices = vertices
    return True


def remove_back_to_back_artifacts(mesh):
    """Remove tiny, canceling triangle pairs only when the remaining shell is solid."""
    _, welded = trimesh.grouping.unique_rows(mesh.vertices, digits=8)
    faces = welded[mesh.faces]
    canonical = np.sort(faces, axis=1)
    _, group, counts = np.unique(
        canonical, axis=0, return_inverse=True, return_counts=True
    )
    repeated = np.flatnonzero(counts[group] == 2)
    if not len(repeated):
        return mesh, 0
    pairs = repeated[np.argsort(group[repeated], kind="stable")].reshape(-1, 2)
    a, b = pairs.T
    opposed = np.einsum("ij,ij->i", mesh.face_normals[a], mesh.face_normals[b]) < -0.999
    removed = pairs[opposed].ravel()
    if not len(removed) or mesh.area_faces[removed].sum() > 0.005 * mesh.area:
        return mesh, 0
    keep = np.ones(len(faces), dtype=bool)
    keep[removed] = False
    remaining = trimesh.Trimesh(mesh.vertices, mesh.faces[keep], process=True)
    if not remaining.is_volume:
        return mesh, 0
    repaired = mesh.copy()
    repaired.update_faces(keep)
    repaired.remove_unreferenced_vertices()
    return repaired, len(removed)


def projected_iou(mesh, row, mat, mask):
    camera = trimesh.transform_points(mesh.vertices, mat)
    pixel = camera @ np.asarray(row["intrinsics"]).T
    xy = pixel[:, :2] / np.maximum(pixel[:, 2:], 1e-8)
    indices, _, _ = raster(xy, camera[:, 2], mesh.faces, mask.shape)
    projected = indices >= 0
    return float((projected & mask).sum() / (projected | mask).sum())


def remove_small_mesh_fragments(mesh):
    """Drop small detached faces when the main surface has a valid solid."""
    from adaptive_collision import solid

    ids, inverse = trimesh.grouping.unique_rows(mesh.vertices, digits=8)
    welded = trimesh.Trimesh(mesh.vertices[ids], inverse[mesh.faces], process=False)
    if welded.is_volume:
        return mesh, 0
    groups = trimesh.graph.connected_components(
        welded.face_adjacency, nodes=np.arange(len(mesh.faces)), min_len=1
    )
    areas = np.asarray([mesh.area_faces[group].sum() for group in groups])
    primary = groups[np.argmax(areas)]
    if len(primary) == len(mesh.faces) or mesh.area - areas.max() > 0.005 * mesh.area:
        return mesh, 0
    candidate = welded.submesh([primary], append=True, repair=False)
    model = solid(candidate)
    if model.is_empty() or model.volume() <= 0:
        return mesh, 0
    keep = np.zeros(len(mesh.faces), dtype=bool)
    keep[primary] = True
    repaired = mesh.copy()
    repaired.update_faces(keep)
    repaired.remove_unreferenced_vertices()
    return repaired, len(mesh.faces) - len(primary)


def run(config, reviewed=None, *, preserve_source=False):
    cfg = json.loads(config.read_text())
    if cfg["views"][0].get("world_to_camera"):
        from calibrated_geometry import run as calibrated_fit

        return calibrated_fit(config, reviewed, preserve_source=preserve_source)
    folder = config.parent
    rows = cfg["views"]
    source = folder / "sam3d/consensus-seed42/mesh.glb"
    prediction_anchor(source, rows)
    row = next((r for r in rows if "_layout_seed" in r), None)
    if row is None:
        raise ValueError(
            "SAM3D layout could not be matched to a calibrated input frame"
        )
    mask = cv2.imread(row["mask"], 0) > 0
    samples = json.loads((folder.parent / "recording.json").read_text())["frames"]
    points = observed_points(row, samples)
    raw = trimesh.load(source, force="mesh", process=False)
    mesh, mat, report, cloud = fit_mesh(raw, row, points, mask)
    initial_iou = projected_iou(mesh, row, mat, mask)
    if initial_iou < 0.75:
        candidate = fit_mesh(
            raw,
            row,
            points,
            mask,
            outline_weight=10,
            height_weight=10000,
            depth_weight=120,
        )
        if projected_iou(candidate[0], row, candidate[1], mask) > initial_iou + 0.02:
            mesh, mat, report, cloud = candidate
            report["initial_silhouette_iou"] = initial_iou
            report["operator"] += "+silhouette_weighted_refit"
    mesh, removed = remove_back_to_back_artifacts(mesh)
    if removed:
        report["canceling_triangle_faces_removed"] = removed
    mesh, fragments = remove_small_mesh_fragments(mesh)
    if fragments:
        report["minor_fragment_faces_removed"] = fragments
    from perforated_geometry import preserve_openings

    registered = {**row, "world_to_camera": mat.tolist()}
    mesh, features = preserve_openings(
        mesh, [], {"views": [registered]}, cloud, np.eye(4), folder, preserve_source=preserve_source
    )
    report.update(features)
    if not features and refine_shallow_surface(mesh, cloud):
        report["operator"] += "+observed_radial_profile"
    image = cv2.cvtColor(cv2.imread(row["rgb"]), cv2.COLOR_BGR2RGB)
    valid = cv2.erode(mask.astype("uint8"), np.ones((5, 5), "uint8"))
    view = View(
        str(row["camera"]),
        row["frame"],
        image,
        np.asarray(row["intrinsics"]),
        mat,
        valid={"*": valid},
    )
    view.prepare({"body": mesh})
    projected = view.owner >= 0
    iou = float((projected & mask).sum() / (projected | mask).sum())
    report["anchor_view_id"] = row["id"]
    report["anchor_silhouette_iou"] = iou
    if iou < 0.55:
        raise ValueError(f"Metric alignment failed; silhouette IoU {iou:.3f}")
    if iou >= 0.80 or not getattr(mesh.visual, "material", None):
        textured, appearance = bake_geometry("body", mesh, [view], 1024)
    else:
        textured, appearance = mesh, {"mode": "retain_sam3d_texture"}
    dest = folder / "metric"
    dest.mkdir()
    textured.apply_transform(
        trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    )
    textured.export(dest / "visual.glb")
    textured.visual.material.baseColorTexture.save(dest / "visual.png")
    write_obj(
        dest / "visual.obj",
        textured.vertices,
        textured.faces,
        textured.vertex_normals,
        textured.visual.uv,
        textured.faces,
    )
    write_json(dest / "fit.json", dict(**report, appearance=appearance))


if __name__ == "__main__":
    args = [v for v in sys.argv[2:] if v != "--preserve-source"]
    run(Path(sys.argv[1]), json.loads(args[0]) if args else None, preserve_source="--preserve-source" in sys.argv[2:])
