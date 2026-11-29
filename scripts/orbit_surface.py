"""Recover a metric, photo-textured visual hull from registered static-object views."""

import json

import cv2
import numpy as np
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes

from photo_bake import View, bake_part
from tracking_spec import write_json


def project(points, pose, K):
    xyz = points @ pose[:3, :3].T + pose[:3, 3]
    pix = xyz @ K.T
    return pix[:, :2] / np.maximum(pix[:, 2:], 1e-8), xyz[:, 2] > 0


def observations(root, recording=None):
    recording = recording or root
    cams = json.loads((recording / "cameras/cameras.json").read_text())["views"]
    views = []
    for name, cam in sorted(cams.items()):
        pose = np.eye(4)
        pose[:3] = cam["pose"]
        rgb = cv2.imread(str(recording / "frames" / name))
        mask = cv2.imread(str(root / "masks" / name.replace(".jpg", ".png")), 0)
        if np.count_nonzero(mask) < 100:
            continue
        size = (rgb.shape[1] // 2, rgb.shape[0] // 2)
        K = np.diag([size[0] / rgb.shape[1], size[1] / rgb.shape[0], 1.0]) @ np.array(
            cam["K"]
        )
        rgb = cv2.cvtColor(
            cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
        )
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        views.append(View(name, int(name[:-4]), rgb, K, pose, valid={"*": mask}))
    if len(views) < 8:
        raise ValueError("Insufficient nonempty registered masks")
    return views


def field(points, views, distances):
    # Off-image regions are unknown. Tolerate occasional mask errors or occlusions.
    out = []
    for start in range(0, len(points), 24000):
        q = points[start : start + 24000]
        values = np.full((len(views), len(q)), np.nan, np.float32)
        for i, (v, dist) in enumerate(zip(views, distances)):
            xy, front = project(q, v.camera_from_asset, v.K)
            x, y = np.rint(xy).astype(int).T
            ok = front & (x >= 0) & (x < dist.shape[1]) & (y >= 0) & (y < dist.shape[0])
            values[i, ok] = dist[y[ok], x[ok]]
        count = np.isfinite(values).sum(axis=0)
        values.sort(axis=0)
        value = values[np.maximum(0, (count * 0.09).astype(int)), np.arange(len(q))]
        out.append(np.where(count >= max(5, len(views) // 3), value, -8))
    return np.concatenate(out)


def body_frame(views, pts):
    centers = np.array([np.linalg.inv(v.camera_from_asset)[:3, 3] for v in views])
    _, _, axes = np.linalg.svd(centers - centers.mean(axis=0), full_matrices=False)
    up = axes[-1]
    if up @ (centers.mean(axis=0) - pts.mean(axis=0)) < 0:
        up = -up
    right = views[0].camera_from_asset[0, :3]
    right = right - up * (up @ right)
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(up, right), up], axis=1)


def scale_mesh(mesh, views, spec):
    v = next((v for v in views if v.frame == spec["frame"]), None)
    if v is None:
        raise ValueError("Scale reference frame was not registered")
    xy = np.asarray(spec["pixels_normalized"]) * (np.array(v.image.shape[1::-1]) - 1)
    pose = v.camera_from_asset
    origin = np.linalg.inv(pose)[:3, 3]
    directions = (np.c_[xy, np.ones(2)] @ np.linalg.inv(v.K).T) @ pose[:3, :3]
    hits, rays, _ = mesh.ray.intersects_location(np.tile(origin, (2, 1)), directions)
    if set(rays) != {0, 1}:
        raise ValueError(
            "Scale reference endpoints must both land on the reconstructed surface"
        )
    points = [
        min(hits[rays == i], key=lambda p: np.linalg.norm(p - origin)) for i in range(2)
    ]
    span = np.linalg.norm(points[1] - points[0])
    scale = spec["meters"] / span
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid scale reference")
    return scale


def reconstruct(root, cfg, recording=None, *, scale_only=False):
    recording = recording or root
    views = observations(root, recording)
    folder = root / "surface"
    mats = []
    for v in views:
        mask = (v.valid["*"] != 0).astype("uint8")
        mats.append(
            cv2.distanceTransform(mask, cv2.DIST_L2, 3)
            - cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
        )
    pts = np.load(recording / "cameras/landmarks.npy")
    pts = pts[field(pts, views, mats) > 0]
    if len(pts) < 30:
        raise ValueError("Too few multi-view foreground landmarks to bound the object")
    axes = body_frame(views, pts)
    center = np.median(pts, axis=0)
    for v in views:
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = axes, center
        v.camera_from_asset = v.camera_from_asset @ transform
    local = (pts - center) @ axes
    from orbit_planes import fit_plane, carve

    planes = [
        fit_plane(root, i, spec, views, local)
        for i, spec in enumerate(cfg.get("surface_planes", []))
    ]
    lower, upper = np.percentile(local, [0.5, 99.5], axis=0)
    span = max(upper - lower)
    lower -= 0.28 * span
    upper += 0.28 * span
    step = span / 160
    grid = [np.arange(a, b, step) for a, b in zip(lower, upper)]
    volume = np.empty(tuple(map(len, grid)), np.float32)
    for i in range(0, len(grid[0]), 6):
        xx = np.stack(
            np.meshgrid(grid[0][i : i + 6], *grid[1:], indexing="ij"), axis=-1
        )
        query = xx.reshape(-1, 3)
        sdf = np.minimum(field(query, views, mats), carve(query, planes, step))
        volume[i : i + 6] = sdf.reshape(xx.shape[:-1])
    volume = ndimage.gaussian_filter(np.clip(volume, -5, 5), 0.65)
    inside = volume > 0
    labels, n = ndimage.label(inside)
    largest = np.argmax(np.bincount(labels[inside])) if n else 0
    if not largest:
        raise ValueError("No supported object volume")
    volume[(labels > 0) & (labels != largest)] = -1
    if any(np.any(np.take(volume, [0, -1], axis=a) > 0) for a in range(3)):
        raise ValueError("Visual hull extends outside foreground landmark bounds")
    vertices, faces, _, _ = marching_cubes(
        volume, level=0, spacing=(step,) * 3, allow_degenerate=False
    )
    mesh = trimesh.Trimesh(vertices=vertices + lower, faces=faces)
    mesh.fix_normals()
    if mesh.volume < 0:
        mesh.invert()
    # Simplify before UV charting to avoid encoding individual voxels in the atlas.
    import manifold3d as m3d

    solid = m3d.Manifold(
        m3d.Mesh(
            np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32)
        )
    )
    if solid.is_empty():
        raise ValueError("Recovered surface is not a valid solid")
    simple = solid.simplify(step * 0.48).to_mesh()
    mesh = trimesh.Trimesh(simple.vert_properties[:, :3], simple.tri_verts)
    if mesh.volume < 0:
        mesh.invert()
    scale = cfg.get("scale_m_per_sfm_unit")
    if scale is None:
        scale = scale_mesh(mesh, views, cfg["width_reference"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid scene scale")
    if scale_only:
        return scale
    folder.mkdir(parents=True)
    mesh.apply_scale(scale)
    for v in views:
        v.camera_from_asset[:3, 3] *= scale
    selected = views[:: max(1, len(views) // 12)]
    for v in selected:
        v.prepare({"object": mesh})
    color = np.median(
        np.concatenate([v.image[v.valid["*"] > 0][::150] for v in selected]), axis=0
    )

    def fallback(tri, bary, pts):
        return np.tile(np.r_[color, 255].astype("uint8"), (len(tri), 1)), np.zeros(
            len(tri), bool
        )

    uv, image, report, *_ = bake_part("object", mesh, selected, 1024, fallback)
    if report["photo_area_fraction"] < 0.25:
        raise ValueError("Photographs cover too little of the reconstructed surface")
    if planes:
        from orbit_planes import panel_texture

        image, report["panel_photographs"] = panel_texture(
            root, mesh, uv, image, views, cfg["surface_planes"]
        )
    image.save(folder / "basecolor.png")
    visual = trimesh.Trimesh(
        mesh.triangles.reshape(-1, 3),
        np.arange(len(mesh.faces) * 3).reshape(-1, 3),
        visual=trimesh.visual.TextureVisuals(uv=uv.reshape(-1, 2), image=image),
        process=False,
    )
    visual.export(folder / "mesh.glb")
    write_json(
        folder / "evidence.json",
        dict(
            method="multi-view silhouette intersection with photographic UV baking",
            fitted_planes=[p[3] for p in planes],
            width_reference=cfg.get("width_reference"),
            scale_m_per_sfm_unit=scale,
            voxel_pitch_m=step * scale,
            frames=[v.frame for v in views],
            registered_poses={v.camera: v.camera_from_asset.tolist() for v in views},
            texture=report,
            gravity_source="normal to camera orbit plane",
        ),
    )
