"""Bake registered RGB observations onto the unchanged triangles of an asset."""

from dataclasses import dataclass, field

import cv2
import numpy as np
import trimesh
import xatlas
from PIL import Image
from scipy.ndimage import distance_transform_edt


def raster(xy, z, faces, shape):
    """Nearest triangle and perspective-correct barycentrics at integer pixel centers."""
    height, width = shape
    ids = np.full(height * width, -1, np.int32)
    depth = np.full(ids.size, np.inf, np.float32)
    weights = np.zeros((ids.size, 3), np.float32)
    tri = xy[faces]
    good = np.isfinite(tri).all(axis=(1, 2)) & (z[faces].min(axis=1) > 1e-8)
    tri = np.clip(np.nan_to_num(tri), -1e8, 1e8)
    lo = np.maximum(np.ceil(tri.min(axis=1)).astype(int), 0)
    hi = np.minimum(np.floor(tri.max(axis=1)).astype(int), [width - 1, height - 1])
    size = hi - lo + 1
    valid = np.flatnonzero(good & (size > 0).all(axis=1))
    bins = np.ceil(np.log2(size[valid])).astype(int)
    for group in np.unique(bins, axis=0):
        members = valid[(bins == group).all(axis=1)]
        w, h = size[members].max(axis=0)
        delta = np.indices((h, w))[::-1].reshape(2, -1).T
        step = max(1, 120000 // len(delta))
        for start in range(0, len(members), step):
            ii = members[start : start + step]
            pt = lo[ii, None] + delta
            dx, dy = (pt - tri[ii, :1]).transpose(2, 0, 1)
            b, c = (tri[ii, 1:] - tri[ii, :1]).transpose(1, 2, 0)
            det = b[0] * c[1] - b[1] * c[0]
            inv = np.divide(1.0, det, out=np.zeros_like(det), where=abs(det) > 1e-12)[
                :, None
            ]
            u = (dx * c[1, :, None] - dy * c[0, :, None]) * inv
            v = (dy * b[0, :, None] - dx * b[1, :, None]) * inv
            row, col = np.where(
                (u >= -1e-7)
                & (v >= -1e-7)
                & (u + v <= 1.0000001)
                & (inv != 0)
                & (pt <= hi[ii, None]).all(axis=2)
            )
            if not len(row):
                continue
            i = ii[row]
            x, y = pt[row, col].T
            dest = y * width + x
            bary = (
                np.column_stack(
                    [1 - u[row, col] - v[row, col], u[row, col], v[row, col]]
                )
                / z[faces[i]]
            )
            d = (1 / bary.sum(axis=1)).astype(np.float32)
            # First resolve overlaps within the block, then against earlier blocks.
            order = np.lexsort((i, d, dest))
            chosen = order[np.r_[True, np.diff(dest[order]) != 0]]
            hit = chosen[d[chosen] < depth[dest[chosen]]]
            ix = dest[hit]
            ids[ix], depth[ix], weights[ix] = i[hit], d[hit], bary[hit] * d[hit, None]
    return ids.reshape(shape), depth.reshape(shape), weights.reshape((*shape, 3))


@dataclass
class View:
    camera: str
    frame: int
    image: np.ndarray
    K: np.ndarray
    camera_from_asset: np.ndarray
    poses: dict = field(default_factory=dict)
    valid: dict = field(default_factory=dict)
    priority: dict = field(default_factory=dict)
    components: dict = field(default_factory=dict)
    rest_state: bool = False

    # Images and masks supplied to the baker are already undistorted.
    def coords(self, pts, name):
        mat = self.camera_from_asset @ self.poses.get(name, np.eye(4))
        xyz = pts @ mat[:3, :3].T + mat[:3, 3]
        pix = xyz @ self.K.T
        return pix[:, :2] / np.maximum(pix[:, 2:], 1e-10), xyz[:, 2]

    def prepare(self, parts):
        projected, depths, faces, owners = [], [], [], []
        offset = 0
        for index, (name, g) in enumerate(parts.items()):
            uv, z = self.coords(g.vertices, name)
            projected.append(uv)
            depths.append(z)
            faces.append(g.faces + offset)
            owners.extend([index] * len(g.faces))
            offset += len(g.vertices)
        ids, self.depth, _ = raster(
            np.vstack(projected),
            np.concatenate(depths),
            np.vstack(faces),
            self.image.shape[:2],
        )
        self.owner = np.where(ids >= 0, np.asarray(owners, dtype=np.int32)[ids], -1)
        gray = cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY)
        # Score focus locally, keeping text strokes and their surround in one patch.
        self.focus = cv2.blur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (19, 19))
        self.luminance = cv2.blur(gray, (7, 7))
        self.names = list(parts)
        # Reject a small band at rendered silhouettes. Mask and camera fits are
        # only accurate to a few source pixels at depth/part discontinuities.
        self.core = self.owner.copy()
        for ni in range(len(parts)):
            ok = cv2.erode((self.owner == ni).astype("uint8"), np.ones((5, 5), "uint8"))
            self.core[(self.owner == ni) & (ok == 0)] = -1

    def samples(self, pts, normals, name):
        uv, z = self.coords(pts, name)
        x, y = (
            np.clip(np.rint(uv), [0, 0], np.array(self.image.shape[1::-1]) - 1)
            .astype(int)
            .T
        )
        mat = self.camera_from_asset @ self.poses.get(name, np.eye(4))
        origin = np.linalg.inv(mat)[:3, 3]
        ray = origin - pts
        ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-10)
        incidence = np.sum(normals * ray, axis=1)
        valid = (
            (self.core[y, x] == self.names.index(name)) & (incidence > 0.23) & (z > 0)
        )
        valid &= (uv >= 0).all(axis=1) & (
            uv < np.array(self.image.shape[1::-1]) - 1
        ).all(axis=1)
        # At grazing angles the center of a source pixel and the texel need not coincide.
        valid &= abs(z - self.depth[y, x]) < 2.2 * z / (
            self.K[0, 0] * np.maximum(0.15, incidence)
        )
        for key in ("*", name):
            if key in self.valid:
                valid &= self.valid[key][y, x] != 0
        for bounds, mask in self.components.get(name, ()):
            # A welded child still owns its photographic silhouette. Interior
            # box points distinguish a protruding attachment from its host face.
            child = ((pts > bounds[0] + 1e-6) & (pts < bounds[1] - 1e-6)).all(axis=1)
            on_boundary = ((pts >= bounds[0] - 1e-6) & (pts <= bounds[1] + 1e-6)).all(
                axis=1
            )
            valid &= (~child | mask[y, x]) & (on_boundary | ~mask[y, x])
        colors = self.image[y, x]
        score = self.K[0, 0] / np.maximum(z, 1e-8) * np.maximum(incidence, 0) ** 1.4
        score *= (1 + np.minimum(self.focus[y, x], 32) / 64) * self.priority.get(
            name, 1.0
        )
        return np.where(valid, score, 0), colors, uv


def unwrap(mesh, resolution):
    # Wavefront and GLB frequently duplicate vertices at UV seams. Weld only for charting.
    verts, inv = np.unique(mesh.vertices.astype("float32"), axis=0, return_inverse=True)
    faces = inv[mesh.faces].astype("uint32")
    atlas = xatlas.Atlas()
    atlas.add_mesh(verts, faces)
    opts = xatlas.PackOptions()
    opts.resolution = resolution
    opts.padding = 5
    atlas.generate(pack_options=opts)
    mapping, indices, uv = atlas[0]
    if not np.array_equal(mapping[indices], faces):
        raise ValueError("UV generation changed triangle order")
    return uv[indices], trimesh.graph.connected_component_labels(
        trimesh.graph.face_adjacency(faces=indices), node_count=len(indices)
    )


def bake_part(
    name,
    mesh,
    views,
    resolution,
    fallback,
    *,
    continuous_planes=False,
    hidden_at_rest=None,
    preserve_inferred_fallback=False,
):
    """One dominant observation per smooth normal direction, with local alternatives for holes."""
    uv, chart_faces = unwrap(mesh, resolution)
    face = np.arange(len(mesh.faces) * 3).reshape(-1, 3)
    ids, _, weights = raster(
        uv.reshape(-1, 2) * [resolution, -resolution] + [-0.5, resolution - 0.5],
        np.ones(face.size),
        face,
        (resolution, resolution),
    )
    covered = ids >= 0
    tri, bary = ids[covered], weights[covered]
    if not len(tri):
        raise ValueError(f"Empty UV atlas for {name}")
    pts = np.einsum("ij,ijk->ik", bary, mesh.triangles[tri])
    normals = mesh.face_normals[tri]
    rgba, sourced = fallback(tri, bary, pts)
    # Prefer one camera on a contiguous chart. Chart normals on curved surfaces
    # still vary smoothly, so back-facing/severely foreshortened observations lose.
    chart = chart_faces[tri]
    if continuous_planes:
        # Subdivision can leave T-junctions in a planar wall. UV charts on both
        # sides still represent the same physical surface.
        planes = np.column_stack(
            (
                mesh.face_normals,
                np.einsum("ij,ij->i", mesh.face_normals, mesh.triangles_center)
                / max(mesh.extents.max(), 1e-9),
            )
        ).round(5)
        _, plane_ids = np.unique(planes, axis=0, return_inverse=True)
        chart = plane_ids[tri]
    scores = []
    brightness = []
    total = np.maximum(1, np.bincount(chart))
    stride = max(1, len(tri) // 16000)
    measured = []
    quality = []
    main_score = []
    for view in views:
        score, rgb, xy = view.samples(pts, normals, name)
        if view.rest_state and hidden_at_rest is not None:
            score[hidden_at_rest[tri]] = 0
        x, y = (
            np.clip(xy.round(), [0, 0], np.array(view.image.shape[1::-1]) - 1)
            .astype(int)
            .T
        )
        brightness.append(view.luminance[y, x])
        mean = np.bincount(chart, weights=score, minlength=len(total)) / total
        measured.append(rgb[::stride].astype(float))
        quality.append(score[::stride] > 0)
        main_score.append(mean)
        score = np.where(score > 0, 0.16 * score + 0.84 * mean[chart], 0)
        scores.append(score.astype("float32"))
    scores = np.asarray(scores)
    brightness = np.asarray(brightness)
    # An occluder leaking past a silhouette mask tends to disagree with the
    # other visible views over an entire neighborhood. Compare low frequencies
    # before selecting the sharp RGB, without blurring printed detail.
    for start in range(0, len(tri), 32000):
        block = slice(start, start + 32000)
        val = scores[:, block]
        real = val > 0
        light = brightness[:, block].astype("int16")
        votes = np.zeros_like(light)
        for i in range(len(views)):
            votes[i] = ((np.abs(light - light[i]) < 32) & real).sum(axis=0)
        strongest = np.where(real, votes, 0).max(axis=0)
        # Two mutually consistent views can outvote an isolated color.
        # A lone foreground occluder must not win on sharpness alone.
        val[(votes == 1) & (strongest[None, :] >= 2)] = 0
    winner = scores.argmax(axis=0).astype("int16")
    winner[scores.max(axis=0) <= 0] = -1

    # Match exposure using robust color differences of the same surface points.
    # A whole patch receives one correction, so letter strokes remain sharp.
    dominant = np.argmax(main_score, axis=0)
    offsets = np.zeros((len(views), len(total), 3), np.float32)
    for c in np.unique(chart):
        anchor = dominant[c]
        patch = chart[::stride] == c
        for i in range(len(views)):
            common = patch & quality[anchor] & quality[i]
            if i != anchor and common.sum() >= 16:
                offsets[i, c] = np.clip(
                    np.median(measured[anchor][common] - measured[i][common], axis=0),
                    -36,
                    36,
                )
    for i, view in enumerate(views):
        selected = winner == i
        if not selected.any():
            continue
        xy, _ = view.coords(pts[selected], name)
        # Use bilinear RGB only within the valid patch; eroded masks protect filter taps.
        indices = np.flatnonzero(selected)
        for block in np.array_split(np.arange(len(xy)), 1 + len(xy) // 25000):
            colors = cv2.remap(
                view.image, xy[block, None].astype("float32"), None, cv2.INTER_LINEAR
            )[:, 0]
            ids_in_part = indices[block]
            rgba[ids_in_part, :3] = np.clip(
                colors + offsets[i, chart[ids_in_part]], 0, 255
            )
    direct = winner >= 0
    inferred = ~direct & ~sourced
    # Extend only low-frequency color within each connected surface. This keeps
    # exposure continuous at holes without cloning lettering or markings.
    cy, cx = np.where(covered)
    for idx in np.unique(chart[~direct]):
        cells = chart == idx
        observed = cells & direct
        if not observed.any():
            continue
        if continuous_planes:
            axes = np.delete(
                np.arange(3), np.argmax(abs(normals[np.flatnonzero(cells)[0]]))
            )
            plane = pts[cells][:, axes]
            xy = np.rint(
                (plane - plane.min(axis=0)) * 240 / max(mesh.extents.max(), 1e-9)
            ).astype(int)
            x, y = xy.T
        else:
            y, x = cy[cells], cx[cells]
            y = y - y.min()
            x = x - x.min()
        shape = (y.max() + 1, x.max() + 1)
        seen = np.zeros(shape, "uint8")
        keep = direct[cells]
        oy, ox = y[keep], x[keep]
        seen[oy, ox] = 1
        bins = oy * shape[1] + ox
        hits = np.maximum(1, np.bincount(bins, minlength=seen.size)).reshape(shape)
        palette = np.stack(
            [
                np.bincount(
                    bins, weights=rgba[observed, i], minlength=seen.size
                ).reshape(shape)
                / hits
                for i in range(3)
            ],
            axis=2,
        ).astype("float32")
        sigma = max(2.0, min(shape) * 0.05)
        weight = cv2.GaussianBlur(seen.astype("float32"), (0, 0), sigma)
        low = cv2.GaussianBlur(palette * seen[:, :, None], (0, 0), sigma) / np.maximum(
            weight[:, :, None], 1e-6
        )
        distance, nearest = distance_transform_edt(seen == 0, return_indices=True)
        local = low[tuple(nearest)][y, x]
        take = ~direct[cells]
        # Preserve a credible source map away from the boundary with real RGB.
        mix = np.exp(-distance[y, x] / max(2.0, sigma))
        if not preserve_inferred_fallback:
            mix[inferred[cells]] = 1.0
        colors = rgba[cells, :3].copy()
        colors[take] = np.clip(
            colors[take] * (1 - mix[take, None]) + local[take] * mix[take, None], 0, 255
        )
        rgba[cells, :3] = colors
    pixels = np.zeros((*ids.shape, 4), np.uint8)
    pixels[covered] = rgba
    near = distance_transform_edt(~covered, return_distances=False, return_indices=True)
    pixels = pixels[tuple(near)]
    image = Image.fromarray(pixels)
    if rgba[:, 3].min() == 255:
        image = image.convert("RGB")
    # Weight texels by their physical area per triangle, including subpixel faces.
    counts = np.bincount(tri, minlength=len(mesh.faces))
    areas = mesh.area_faces
    area = areas[tri] / counts[tri] / mesh.area
    source_fraction = float(area[~direct & sourced].sum())
    direct_fraction = float(area[direct].sum())
    report = {
        "photo_area_fraction": direct_fraction,
        "source_area_fraction": source_fraction,
        "completion_area_fraction": max(0.0, 1 - direct_fraction - source_fraction),
        "subpixel_area_fraction": float(areas[counts == 0].sum() / mesh.area),
        "views": [
            {
                "camera": v.camera,
                "frame": v.frame,
                "photo_area_fraction": float(area[winner == i].sum()),
            }
            for i, v in enumerate(views)
            if np.any(winner == i)
        ],
    }
    return uv, image, report, tri, area, direct, counts == 0
