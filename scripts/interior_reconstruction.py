"""Fit cavity openings and internal surfaces in the registered housing coordinate frame."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


class CavityFrame:
    """A local frame with XY in the opening and +Z outward."""

    def __init__(self, housing, face):
        self.h = housing
        orientations = {"+Z": (0, 1, 2), "+Y": (2, 0, 1), "+X": (1, 2, 0)}
        if face not in orientations:
            raise ValueError("Use an outward +X, +Y or +Z housing face")
        self.axes = list(orientations[face])
        self.size = housing.size[self.axes]
        self.to_asset = np.eye(3)[self.axes]

    def asset(self, p):
        return np.asarray(p) @ self.to_asset

    def project(self, camera, p):
        return self.h.project(camera, self.asset(p))

    def intersect(self, camera, xy, axis, offset):
        k, d, rv, t = self.h.views.cameras[camera]
        rot = cv2.Rodrigues(rv)[0]
        uv = cv2.undistortPoints(np.asarray(xy, float).reshape(-1, 1, 2), k, d).reshape(
            -1, 2
        )
        rays = (np.c_[uv, np.ones(len(uv))] @ rot @ self.h.rotation)[:, self.axes]
        origin = ((-rot.T @ t - self.h.translation) @ self.h.rotation)[self.axes]
        return origin + rays * ((offset - origin[axis]) / rays[:, axis])[:, None]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def require_views(rows):
    fit = [r for r in rows if r["role"] == "fit"]
    check = [r for r in rows if r["role"] == "check"]
    a, b = {r["camera"] for r in fit}, {r["camera"] for r in check}
    if len(a) < 2 or not b or a & b:
        raise ValueError(
            "Interior fit needs two calibrated fitting cameras and a separate validation camera"
        )
    return fit, check


def fit_loop(frame, rows, key, labels):
    points = []
    for label in labels:
        obs = [(r["camera"], r[key][label]) for r in rows if label in r.get(key, {})]
        if len({c for c, _ in obs}) < 2:
            raise ValueError(f"Need two fitting cameras for {key}/{label}")

        def err(p):
            return np.concatenate([frame.project(c, [p])[0] - xy for c, xy in obs])

        fit = least_squares(err, frame.size * 0.5)
        if np.linalg.matrix_rank(fit.jac) < 3 or np.linalg.cond(fit.jac) > 100:
            raise ValueError(f"Poor triangulation geometry for {label}")
        points.append(fit.x)
    return np.asarray(points)


def rim_points(params, axis, count=720):
    a, b, h, r = params
    theta = np.arange(count) * 2 * np.pi / count
    points = np.stack(
        [a + r * np.cos(theta), b + r * np.sin(theta), np.full(count, h)], axis=1
    )
    return np.insert(points[:, :2], axis, h, axis=1)


def fit_rim(frame, train, check, key, axis, init):
    def residual(params, rows):
        a, b, h, r = params
        errors = []
        for row in rows:
            xy = row.get(key, [])
            if not xy:
                continue
            pts = frame.intersect(row["camera"], xy, axis, h)
            dims = [i for i in range(3) if i != axis]
            delta = pts[:, dims] - [a, b]
            length = np.linalg.norm(delta, axis=1)
            radial = pts.copy()
            radial[:, dims] = [a, b] + r * delta / np.maximum(length[:, None], 1e-9)
            uv = frame.project(row["camera"], radial)
            errors.extend((uv - xy).ravel())
        return np.array(errors)

    train, check = require_views(
        [r for r in [*train, *check] if len(r.get(key, [])) >= 3]
    )
    opt = least_squares(lambda p: residual(p, train), init, loss="soft_l1", f_scale=2)
    if opt.x[-1] <= 0 or np.linalg.cond(opt.jac) > 150:
        raise ValueError("Ill-conditioned rim fit")
    ring = rim_points(opt.x, axis)

    def distances(rows):
        return np.concatenate(
            [cKDTree(frame.project(r["camera"], ring)).query(r[key])[0] for r in rows]
        )

    return opt.x, rms(distances(train)), rms(distances(check))


def reconstruct(housing, cavity, refs):
    if not cavity.get("views"):
        return (
            cavity,
            None,
            {
                "id": cavity.get("id"),
                "source": "inferred_legacy_bounds",
                "bounds": cavity["bounds"],
                "evidence": cavity.get("evidence"),
            },
        )
    f = CavityFrame(housing, cavity.get("face", "+Z"))
    rows = cavity["views"]
    if any(r["ref"] not in refs for r in rows):
        raise ValueError("Interior measurements must refer to selected open frames")
    train, check = require_views(rows)
    profile = cavity["profile"]
    if profile == "circular":
        a, b, h, r = [f.size[0] / 2, f.size[1] / 2, f.size[2], min(f.size[:2]) * 0.35]
        params, fit_px, hold_px = fit_rim(
            f, train, check, "opening_rim", 2, [a, b, h, r]
        )
        loop = rim_points(params, 2, 48)
        labels = []
    else:
        labels = (
            ["bl", "br", "tr", "tl"]
            if profile == "rectangular"
            else cavity["perimeter_order"]
        )
        if (
            profile not in ("rectangular", "polygon")
            or len(set(labels)) != len(labels)
            or len(labels) < 3
        ):
            raise ValueError("Invalid cavity perimeter")
        loop = fit_loop(f, train, "opening", labels)
        if profile == "rectangular":

            def rect(p):
                x0, x1, y0, y1, z = p
                return np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])

            def cost(p):
                verts = rect(p)
                return np.concatenate(
                    [
                        (f.project(r["camera"], [verts[i]])[0] - r["opening"][k])
                        for r in train
                        for i, k in enumerate(labels)
                        if k in r.get("opening", {})
                    ]
                )

            loop = rect(
                least_squares(
                    cost,
                    [
                        loop[:, 0].min(),
                        loop[:, 0].max(),
                        loop[:, 1].min(),
                        loop[:, 1].max(),
                        loop[:, 2].mean(),
                    ],
                ).x
            )
        else:
            loop[:, 2] = np.mean(loop[:, 2])

        def errors(rows):
            return [
                np.linalg.norm(f.project(r["camera"], [loop[i]])[0] - r["opening"][k])
                for r in rows
                for i, k in enumerate(labels)
                if k in r.get("opening", {})
            ]

        if len({k for r in check for k in r.get("opening", {})}) < 3:
            raise ValueError("At least three independent aperture landmarks required")
        fit_px, hold_px = rms(errors(train)), rms(errors(check))
    if max(fit_px, hold_px) > 5:
        raise ValueError(
            f"Aperture reprojection exceeds 5 px: fit {fit_px:.2f}, held out {hold_px:.2f}"
        )
    lo, hi = loop.min(0), loop.max(0)
    front = hi[2]
    depth_support = [front]
    detail = None
    surfaces = {"opening": dict(status="measured", fit_px=fit_px, heldout_px=hold_px)}
    if profile == "rectangular" and f.axes[1] == 1:
        for wall in ("left", "right"):
            error = []
            for row in rows:
                xy = row.get("floor_seams", {}).get(wall)
                if xy is None:
                    continue
                p = f.intersect(row["camera"], [xy], 1, lo[1])[0]
                p[0] = lo[0] if wall == "left" else hi[0]
                if row["role"] == "fit":
                    depth_support.append(p[2])
                else:
                    error.append(np.linalg.norm(f.project(row["camera"], [p])[0] - xy))
            if error and rms(error) > 5:
                raise ValueError(f"{wall} floor seam exceeds 5 px in held-out view")
            surfaces[wall + "_floor_edge"] = dict(
                status="measured"
                if error and any(wall in r.get("floor_seams", {}) for r in train)
                else "inferred",
                heldout_px=rms(error) if error else None,
            )
    if cavity.get("attachment"):
        spec = cavity["attachment"]
        if spec["shape"] != "horizontal_disc":
            raise ValueError("Unsupported interior attachment")
        up = f.axes.index(1)
        horizontal = [i for i in range(3) if i != up]
        center = (lo + hi) / 2
        center[2] = front * 0.5
        if up != 2:
            center[up] = lo[up] + 0.01
        radius = min(hi[i] - lo[i] for i in horizontal if i != 2) * 0.39
        params, fit, held = fit_rim(
            f, train, check, "rim", up, [*center[horizontal], center[up], radius]
        )
        if max(fit, held) > 5:
            raise ValueError(
                f"Accessory rim reprojection exceeds tolerance: {fit:.2f}/{held:.2f} px"
            )
        center[horizontal] = params[:2]
        center[up], r = params[2:]
        thick = min(0.004, r * 0.04)
        bounds = np.stack([center - r, center + r])
        bounds[:, up] = [center[up] - thick, center[up]]
        if bounds[1, 2] > front + 0.005 or any(
            bounds[0, i] < lo[i] - 0.005 or bounds[1, i] > hi[i] + 0.005
            for i in horizontal
            if i != 2
        ):
            raise ValueError("Accessory does not fit aperture envelope")
        depth_support.append(bounds[0, 2])
        if up != 2:
            bottom = min(lo[up], bounds[0, up])
            surfaces["floor"] = dict(
                status="inferred_between_sill_and_disc",
                sill_y_m=float(lo[up]),
                floor_y_m=float(bottom),
            )
            lo[up] = bottom
        detail = dict(
            id=spec["id"],
            parent="body",
            shape="disc",
            bounds=(np.sort(f.asset(bounds), axis=0) / housing.size).tolist(),
            axis=[0, 1, 0],
            evidence="Fixed accessory; rim fitted across calibrated views. Thickness inferred.",
        )
        surfaces["disc"] = dict(
            status="measured_rim",
            fit_px=fit,
            heldout_px=held,
            center_m=f.asset(center).tolist(),
            radius_m=r,
            thickness_m=thick,
        )
    # Estimate back clearance from the known exterior and deepest visible evidence.
    rear_min = max(0.001, min(f.size) * 0.012)
    rear_max = min(depth_support)
    if not rear_min < rear_max:
        raise ValueError("Interior evidence extends outside the housing")
    rear = (rear_min + rear_max) / 2
    back_loop = loop.copy()
    back_loop[:, 2] = rear
    surfaces["back"] = dict(
        status="inferred",
        depth_interval_m=[front - rear_max, front - rear_min],
        depth_m=front - rear,
    )
    if (
        labels
        and all(
            len({r["camera"] for r in train if k in r.get("back", {})}) >= 2
            for k in labels
        )
        and len({k for r in check for k in r.get("back", {}) if k in labels}) >= 3
    ):
        back = fit_loop(f, train, "back", labels)
        errs = [
            np.linalg.norm(f.project(row["camera"], [back[i]])[0] - row["back"][k])
            for row in check
            for i, k in enumerate(labels)
            if k in row.get("back", {})
        ]
        if errs and rms(errs) <= 5 and np.all((back[:, 2] > 0) & (back[:, 2] < front)):
            back_loop = back
            surfaces["back"] = dict(status="measured", heldout_px=rms(errs))
    if profile == "rectangular" and surfaces["back"]["status"] == "inferred":
        for i in (0, 1):
            edge = np.isclose(loop[:, i], loop[:, i].min())
            back_loop[edge, i] = lo[i]
    bounds = np.array(
        [[lo[0], lo[1], back_loop[:, 2].min()], [hi[0], hi[1], f.size[2] + 0.001]]
    )
    built = dict(
        id=cavity["id"],
        bounds=(np.sort(f.asset(bounds), axis=0) / housing.size).tolist(),
    )
    if profile != "rectangular" or surfaces["back"]["status"] == "measured":
        outer = loop.copy()
        outer[:, 2] = f.size[2] + 0.001
        built.update(
            front=f.asset(outer).tolist(),
            back=f.asset(back_loop).tolist(),
            polygon=loop[:, :2].tolist(),
        )
    report = dict(
        id=cavity["id"],
        profile=profile,
        face=cavity.get("face", "+Z"),
        views=[{k: r[k] for k in ("camera", "ref", "role")} for r in rows],
        accessory_ids=[detail["id"]] if detail else [],
        opening_asset_m=f.asset(loop).tolist(),
        back_asset_m=f.asset(back_loop).tolist(),
        surfaces=surfaces,
        walls="Planes through the aperture perimeter; extent toward inferred back is completed.",
        depth_support_m=depth_support,
        bounds=built["bounds"],
    )
    return built, detail, report
