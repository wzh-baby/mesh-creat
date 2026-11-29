"""Fit appearance geometry to corresponding image landmarks in a registered orbit."""

import json

import cv2
import numpy as np
import trimesh
from orbit_surface import body_frame, field, observations
from scipy.optimize import least_squares


def asset_cameras(root, support_transform):
    views = observations(root)
    distances = []
    for view in views:
        mask = (view.valid["*"] > 0).astype(np.uint8)
        distances.append(
            cv2.distanceTransform(mask, 2, 3) - cv2.distanceTransform(1 - mask, 2, 3)
        )
    points = np.load(root / "cameras/landmarks.npy")
    points = points[field(points, views, distances) > 0]
    transform = np.eye(4)
    transform[:3, :3] = body_frame(views, points)
    transform[:3, 3] = np.median(points, axis=0)
    scale = json.loads((root / "surface/evidence.json").read_text())[
        "scale_m_per_sfm_unit"
    ]
    for v in views:
        pose = v.camera_from_asset @ transform
        pose[:3, 3] *= scale
        v.camera_from_asset = pose @ np.linalg.inv(support_transform)
    return {v.frame: v for v in views}


def locate(views, observations, size):
    pixels, projectors = [], []
    for frame, pixel in observations.items():
        v = views[int(frame)]
        pixels.append(
            (np.array(pixel) + 0.5) * v.image.shape[1::-1] / np.asarray(size) - 0.5
        )
        projectors.append(v.K @ v.camera_from_asset[:3])
    P = np.array(projectors)
    pixels = np.array(pixels)
    if len(P) < 2:
        raise ValueError("A surface landmark requires at least two registered views")
    A = (pixels[:, :, None] * P[:, None, 2] - P[:, :2]).reshape(-1, 4)
    x, _, rank, _ = np.linalg.lstsq(A[:, :3], -A[:, 3], rcond=None)
    if rank < 3:
        raise ValueError("Landmark observations need a camera baseline")

    def residual(q):
        uvz = P[:, :, :3] @ q + P[:, :, 3]
        return (uvz[:, :2] / uvz[:, 2:] - pixels).ravel()

    fitted = least_squares(residual, x, loss="soft_l1", f_scale=2)
    errors = np.linalg.norm(residual(fitted.x).reshape(-1, 2), axis=1)
    if not np.all(np.isfinite(errors)) or np.any(
        (P[:, 2, :3] @ fitted.x + P[:, 2, 3]) <= 0
    ):
        raise ValueError("Landmark did not triangulate in front of the cameras")
    return fitted.x, errors


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def grid_faces(rows, columns, wrap=False):
    i, j = np.meshgrid(
        np.arange(rows - 1), np.arange(columns if wrap else columns - 1), indexing="ij"
    )
    a = i * columns + j
    b = i * columns + (j + 1) % columns
    return np.stack([a, b, b + columns, a, b + columns, a + columns], axis=-1).reshape(
        -1, 3
    )


def fit_padded_outline(root, views, panel, corners):
    from scipy.optimize import minimize

    samples = []
    for frame in panel["fit_frames"]:
        view = views[frame]
        mask = cv2.imread(
            str(root / "plane_masks" / str(panel["mask_index"]) / f"{frame:06}.png"), 0
        )
        mask = (
            cv2.resize(mask, view.image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
            > 0
        ).astype("uint8")
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        boundary = max(contours, key=cv2.contourArea)[:, 0].astype(np.float32)
        distances = cv2.distanceTransform(mask, 2, 3) - cv2.distanceTransform(
            1 - mask, 2, 3
        )
        samples.append((view, boundary[:: max(1, len(boundary) // 70)], distances))
    if len(samples) < 3:
        raise ValueError("Insufficient views for fitting a padded surface")
    left = unit(corners[1] - corners[0])
    far = unit((corners[2] + corners[3] - corners[0] - corners[1]) * 0.5)
    up = unit(np.cross(left, far))
    t = np.arange(72) * 2 * np.pi / 72
    u = (1 + np.sign(np.cos(t)) * abs(np.cos(t)) ** 0.37)[:, None] / 2
    v = (1 + np.sign(np.sin(t)) * abs(np.sin(t)) ** 0.37)[:, None] / 2

    def adjust(p):
        center = corners.mean(axis=0)
        return (
            corners
            + left * (p[0] * ((corners - center) @ left)[:, None])
            + far * (p[1] * ((corners - center) @ far)[:, None])
            + far * p[2]
            + up * p[3]
            + up * (p[4] * ((corners - center) @ far)[:, None])
        )

    def score(p):
        a, b, c, d = adjust(p)
        ring = (1 - v) * ((1 - u) * a + u * b) + v * ((1 - u) * c + u * d)
        pts = np.vstack([ring, ring - up * 0.8 * panel["thickness_m"]])
        loss = 0
        for view, edge, sd in samples:
            xy, _ = view.coords(pts, "object")
            hull = cv2.convexHull(xy.astype(np.float32))[:, 0]
            along = np.linspace(0, 1, 5)[:, None, None]
            uv = (
                hull[None] + along * (np.roll(hull, -1, axis=0) - hull)[None]
            ).reshape(-1, 2)
            x, y = uv.round().astype(int).T
            ok = (x > 1) & (x < sd.shape[1] - 2) & (y > 1) & (y < sd.shape[0] - 2)
            x, y = x[ok], y[ok]
            dist = sd[y, x]
            # Another part may hide the true outline. Background violations and
            # deeply interior predictions remain observable from this camera.
            use = (dist > 0) | (view.valid["*"][y, x] == 0)
            loss += np.minimum(abs(dist[use]), 20).sum() / max(len(dist), 1)
            outside = [
                max(0.0, -cv2.pointPolygonTest(hull, tuple(q.tolist()), True))
                for q in edge
            ]
            loss += np.minimum(outside, 20).mean()
        return loss / len(samples)

    fit = minimize(
        score,
        np.zeros(5),
        method="Powell",
        bounds=[
            (-0.22, 0.22),
            (-0.22, 0.22),
            (-0.045, 0.045),
            (-0.06, 0.06),
            (-0.18, 0.18),
        ],
        options={"xtol": 0.0008, "ftol": 0.001},
    )
    if not np.isfinite(fit.fun):
        raise ValueError("Invalid padded surface fit")
    return adjust(fit.x), {
        "frames": panel["fit_frames"],
        "before_px": float(score(np.zeros(5))),
        "after_px": float(fit.fun),
    }


def panel_surface(a, b, c, d, normal, panel):
    def surface(u, v):
        u, v = np.broadcast_arrays(u, v)
        u = u[..., None]
        v = v[..., None]
        return (
            (1 - v) * ((1 - u) * a + u * b)
            + v * ((1 - u) * c + u * d)
            + normal
            * (
                -panel.get("width_bow_m", 0) * 4 * u * (1 - u)
                + panel.get("height_bow_m", 0) * 4 * v * (1 - v)
            )
        )

    return surface


def fit_visual(root, spec, transform):
    """Compose fitted visual primitives in the same local frame as the bearing assembly."""
    from PIL import Image
    from scipy.ndimage import distance_transform_edt

    cameras = asset_cameras(root, transform)
    marks = {}
    errors = {}
    for name, obs in spec["landmarks"].items():
        marks[name], err = locate(cameras, obs, spec["annotation_size"])
        errors[name] = float(np.median(err))
    pairs = spec.get("bilateral_pairs", [])
    if pairs:
        lateral = unit(
            np.median([unit(marks[b] - marks[a]) for a, b in pairs], axis=0) * [1, 1, 0]
        )
        middle = np.median([((marks[a] + marks[b]) / 2) @ lateral for a, b in pairs])
        for a, b in pairs:
            delta = marks[b] - marks[a]
            center = (marks[a] + marks[b]) / 2
            center += (middle - center @ lateral) * lateral
            marks[a] = center - (delta @ lateral) * lateral / 2
            marks[b] = center + (delta @ lateral) * lateral / 2

    size = np.array(spec["annotation_size"])
    parts = []
    # The upper half of the atlas carries photo-backed swatches. Each padded panel
    # receives its own lower tile, with masked edge colors extended beyond the border.
    atlas = np.zeros((1024, 1024, 3), np.uint8)
    materials = {}
    for i, (name, source) in enumerate(spec["materials"].items()):
        im = cameras[source["frame"]].image
        x0, y0, x1, y1 = np.rint(
            np.array(source["box"]) * np.tile(im.shape[1::-1] / size, 2)
        ).astype(int)
        patch = im[y0:y1, x0:x1]
        if not patch.size:
            raise ValueError(f"Empty photographic swatch for {name}")
        width = atlas.shape[1] // len(spec["materials"])
        x = i * width
        atlas[:512, x : x + width] = cv2.resize(patch, (width, 512))
        materials[name] = np.array([(x + width / 2) / 1024, 0.75])

    def add(vertices, faces, material, uv=None):
        vertices = np.asarray(vertices).reshape(-1, 3)
        if uv is None:
            uv = np.broadcast_to(materials[material], (len(vertices), 2)).copy()
        parts.append((vertices, np.asarray(faces).reshape(-1, 3), uv))

    def strip(points, width_axis, normal, half_width, half_depth, material):
        """Closed, rounded rectangular profile following a sampled curve."""
        t = np.arange(12) * 2 * np.pi / 12
        cross = np.sign(np.cos(t)) * abs(np.cos(t)) ** 0.55
        thick = np.sign(np.sin(t)) * abs(np.sin(t)) ** 0.55
        verts = (
            points[:, None]
            + half_width * width_axis[:, None] * cross[None, :, None]
            + half_depth * normal[:, None] * thick[None, :, None]
        )
        faces = grid_faces(len(points), len(t), True)
        ends = np.arange(1, len(t) - 1)
        lids = np.c_[np.zeros_like(ends), ends + 1, ends]
        faces = np.vstack([faces, lids, lids[:, ::-1] + (len(points) - 1) * len(t)])
        # Orient the closed shell before joining it with the other components.
        if trimesh.triangles.mass_properties(verts.reshape(-1, 3)[faces]).volume < 0:
            faces = faces[:, ::-1]
        add(verts, faces, material)

    outline_reports = []
    photos = [p for p in spec["panels"] if p["kind"] == "padded_panel"]
    for panel in spec["panels"]:
        a, b, c, d = [marks[k] for k in panel["corners"]]
        if panel.get("fit_frames"):
            (a, b, c, d), report = fit_padded_outline(
                root, cameras, panel, np.array([a, b, c, d])
            )
            outline_reports.append(report)
        normal = unit(np.cross((b - a + d - c) / 2, (c - a + d - b) / 2))

        surface = panel_surface(a, b, c, d, normal, panel)
        if panel["kind"] == "padded_panel":
            v = cameras[panel["photo_frame"]]
            mask = cv2.imread(
                str(
                    root
                    / "plane_masks"
                    / str(panel["mask_index"])
                    / f"{v.frame:06}.png"
                ),
                0,
            )
            mask = cv2.resize(
                mask, v.image.shape[1::-1], interpolation=cv2.INTER_NEAREST
            )
            mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
            if not np.any(mask):
                raise ValueError("Missing padded panel photo mask")
            yy, xx = np.nonzero(mask)
            x0, x1 = xx.min(), xx.max() + 1
            y0, y1 = yy.min(), yy.max() + 1
            nearest = distance_transform_edt(
                mask[y0:y1, x0:x1] == 0, return_distances=False, return_indices=True
            )
            tile_width = 1024 // len(photos)
            tile_x = photos.index(panel) * tile_width
            atlas[512:, tile_x : tile_x + tile_width] = cv2.resize(
                v.image[y0:y1, x0:x1][tuple(nearest)], (tile_width, 512)
            )
            t = np.arange(96) * 2 * np.pi / 96
            cu = np.sign(np.cos(t)) * abs(np.cos(t)) ** 0.37
            cv = np.sign(np.sin(t)) * abs(np.sin(t)) ** 0.37
            thickness = panel["thickness_m"]
            crown = panel["crown_m"]
            rings = []
            uvs = []
            levels = [
                (0.001, -thickness),
                (0.92, -thickness),
                (0.977, -0.91 * thickness),
                (1.0, -0.55 * thickness),
                (1.0, -0.21 * thickness),
                (0.978, 0),
                (0.90, 0.48 * crown),
                (0.70, 0.8 * crown),
                (0.40, crown),
                (0.001, crown),
            ]
            for radius, z in levels:
                verts = (
                    surface(0.5 + 0.5 * radius * cu, 0.5 + 0.5 * radius * cv)
                    + normal * z
                )
                pix = v.coords(verts, "object")[0]
                relative = np.clip((pix - [x0, y0]) / [x1 - x0, y1 - y0], 0.004, 0.996)
                rings.append(verts)
                uvs.append(
                    np.c_[
                        (tile_x + relative[:, 0] * tile_width) / 1024,
                        (1 - relative[:, 1]) * 0.5,
                    ]
                )
            f = grid_faces(len(levels), len(t), True)
            end = np.arange(1, len(t) - 1)
            cap = np.c_[np.zeros_like(end), end + 1, end]
            add(
                rings,
                np.vstack([f, cap, cap[:, ::-1] + (len(levels) - 1) * len(t)]),
                panel["material"],
                np.vstack(uvs),
            )
        elif panel["kind"] == "woven_panel":
            span = np.linalg.norm(b - a)
            height = np.linalg.norm(c - a)
            rw = panel["frame_width_m"]
            ru, rv = rw / span, rw / height
            # Each filament has physical width and open space on both sides. No room
            # background is sampled or stored as the color of the textile.
            for axis, (count, fill) in enumerate(
                zip(panel["thread_counts"], panel["thread_fill"])
            ):
                if count < 1 or not 0 < fill < 1:
                    raise ValueError("Invalid woven panel pitch or fill")
                u = np.linspace(ru * 0.5, 1 - ru * 0.5, 19)
                v = np.linspace(rv * 0.5, 1 - rv * 0.5, 19)
                for center in (np.arange(count) + 0.5) / count:
                    if axis == 0:
                        xy = surface(
                            center + np.array([-1, 1])[None, :] * fill / (2 * count),
                            v[:, None],
                        )
                    else:
                        xy = surface(
                            u[:, None],
                            center + np.array([-1, 1])[None, :] * fill / (2 * count),
                        )
                    # Use thin closed ribbons so backface culling works from either side.
                    direction = unit(xy[:, 1] - xy[:, 0])
                    tangent = unit(np.gradient(xy.mean(axis=1), axis=0))
                    thickness_axis = unit(np.cross(direction, tangent))
                    pts = np.stack(
                        [
                            xy[:, 0],
                            xy[:, 1],
                            xy[:, 1] + thickness_axis * 0.00035,
                            xy[:, 0] + thickness_axis * 0.00035,
                        ],
                        axis=1,
                    )
                    add(pts, grid_faces(len(pts), 4, True)[:, ::-1], panel["material"])
            for h in (True, False):
                for edge in (0, 1):
                    t = np.linspace(0, 1, 40)
                    u, v = (
                        (t, np.full_like(t, (rv / 2 if edge == 0 else 1 - rv / 2)))
                        if h
                        else (np.full_like(t, (ru / 2 if edge == 0 else 1 - ru / 2)), t)
                    )
                    pts = surface(u, v)
                    tangent = unit(np.gradient(pts, axis=0))
                    width_axis = unit(np.cross(normal, tangent))
                    strip(
                        pts,
                        width_axis,
                        unit(np.cross(tangent, width_axis)),
                        rw / 2,
                        panel["frame_depth_m"] / 2,
                        panel["rim_material"],
                    )
            support = panel.get("lumbar")
            if support:
                v0, v1 = support["span"]
                u = np.linspace(ru * 0.65, 1 - ru * 0.65, 48)
                lower, upper = (
                    surface(u, np.full_like(u, v0)),
                    surface(u, np.full_like(u, v1)),
                )
                strip(
                    (lower + upper) / 2 - normal * 0.011,
                    unit(upper - lower),
                    np.tile(normal, (len(u), 1)),
                    np.linalg.norm(upper - lower, axis=1)[:, None, None] / 2,
                    support["thickness_m"] / 2,
                    support["material"],
                )
        else:
            raise ValueError(f"Unsupported surface primitive {panel['kind']}")

    rear = spec.get("rear_frame")
    if rear:
        tl, tr = [marks[k] for k in rear["top_pair"]]
        bl, br = [marks[k] for k in rear["bottom_pair"]]
        right = unit(tr - tl)
        up = unit(tl + tr - bl - br)
        front = unit(np.cross(right, up))
        ts = np.linspace(0, 1, 30)[:, None]
        for start, end in ((tl, bl), (tr, br)):
            points = start + (end - start) * ts
            width = unit(np.cross(front, unit(end - start)))
            strip(
                points,
                np.tile(width, (len(ts), 1)),
                np.tile(front, (len(ts), 1)),
                rear["width_m"] * 0.5,
                rear["depth_m"] * 0.5,
                rear["material"],
            )
        points = bl + (br - bl) * ts - 4 * ts * (1 - ts) * rear["bow_m"] * front
        strip(
            points,
            np.tile(up, (len(ts), 1)),
            np.tile(front, (len(ts), 1)),
            rear["width_m"] * 0.5,
            rear["depth_m"] * 0.5,
            rear["material"],
        )

    for strap in spec.get("straps", []):
        corners = np.stack([marks[k] for k in strap["corners"]])
        left, right = [marks[k] for k in strap["side_pair"]]
        side = unit(right - left)
        # A bent molded strap has rounded elbows and straight spans between them.
        points = []
        for i, corner in enumerate(corners):
            prev = corners[i - 1] - corner
            nex = corners[(i + 1) % len(corners)] - corner
            radius = min(0.035, np.linalg.norm(prev) * 0.22, np.linalg.norm(nex) * 0.22)
            for t in np.linspace(0, 1, 7):
                points.append(
                    corner
                    + unit(prev) * radius * (1 - t) ** 2
                    + unit(nex) * radius * t**2
                )
        points = np.array(points)
        tangent = unit(np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0))
        width_axis = unit(side - tangent * (tangent @ side)[:, None])
        n = unit(np.cross(tangent, width_axis))
        strip(
            np.vstack([points, points[:1]]),
            np.vstack([width_axis, width_axis[:1]]),
            np.vstack([n, n[:1]]),
            strap["width_m"] / 2,
            strap["thickness_m"] / 2,
            strap["material"],
        )

    offsets = np.cumsum([0] + [len(v) for v, f, uv in parts[:-1]])
    image = Image.fromarray(atlas)
    mesh = trimesh.Trimesh(
        np.vstack([v for v, f, uv in parts]),
        np.vstack([f + off for (_, f, _), off in zip(parts, offsets)]),
        visual=trimesh.visual.TextureVisuals(
            uv=np.vstack([uv for v, f, uv in parts]), image=image
        ),
        process=False,
    )
    return (
        mesh,
        image,
        {
            "padded_outline_fit": outline_reports,
            "landmark_median_error_px": errors,
            "camera_from_asset": {
                str(k): v.camera_from_asset.tolist() for k, v in cameras.items()
            },
        },
    )
