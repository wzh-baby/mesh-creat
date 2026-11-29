"""Register rectangular housings and select motion models by held-out reprojection."""

import itertools

import cv2
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.spatial.transform import Rotation


def rms(errors):
    return float(np.sqrt(np.mean(np.square(errors))))


class Housing:
    def __init__(self, views, observations):
        self.views = views
        points = {}
        for cam, tags in observations.items():
            k, d, rv, tr = views.cameras[cam]
            rot = cv2.Rodrigues(rv)[0]
            for tag, xy in tags.items():
                bit = tuple(int(c) for c in tag)
                if len(bit) != 3 or set(bit) - {0, 1}:
                    raise ValueError(f"Invalid cuboid corner {tag}")
                uv = cv2.undistortPoints(
                    np.array(xy, float).reshape(1, 1, 2), k, d
                ).ravel()
                ray = rot.T @ np.r_[uv, 1.0]
                ray /= np.linalg.norm(ray)
                points.setdefault(bit, []).append(
                    (np.eye(3) - np.outer(ray, ray), -rot.T @ tr)
                )
        bits, xyz = [], []
        for bit, rays in points.items():
            if len(rays) >= 2:
                bits.append([*bit, 1])
                xyz.append(
                    np.linalg.lstsq(
                        np.vstack([p for p, _ in rays]),
                        np.concatenate([p @ o for p, o in rays]),
                        rcond=None,
                    )[0]
                )
        if np.linalg.matrix_rank(bits) < 4:
            raise ValueError(
                "At least four noncoplanar corners require calibrated multiview observations"
            )
        affine = np.linalg.lstsq(bits, xyz, rcond=None)[0]
        dims = np.linalg.norm(affine[:3], axis=1)

        def unpack(p):
            self.rotation = Rotation.from_rotvec(p[:3]).as_matrix()
            self.translation = p[3:6]
            self.size = np.exp(p[6:])

        def residual(params):
            unpack(params)
            return np.concatenate(
                [
                    (
                        self.project(
                            cam,
                            np.array([list(map(int, tag)) for tag in tags]) * self.size,
                        )
                        - list(tags.values())
                    ).ravel()
                    for cam, tags in observations.items()
                ]
            )

        initial = np.r_[
            Rotation.from_matrix((affine[:3] / dims[:, None]).T).as_rotvec(),
            affine[3],
            np.log(dims),
        ]
        fit = least_squares(residual, initial, loss="soft_l1", f_scale=2)
        self.error = rms(residual(fit.x))
        if self.error > 5 or not fit.success:
            raise ValueError(
                f"Static housing registration failed ({self.error:.1f} px RMS)"
            )
        if any(
            np.min(
                (
                    self.world(
                        np.array(list(itertools.product([0, 1], repeat=3))) * self.size
                    )
                    @ cv2.Rodrigues(rv)[0].T
                    + t
                )[:, 2]
            )
            <= 0
            for _, _, rv, t in views.cameras.values()
        ):
            raise ValueError("Housing behind camera")

    def world(self, points):
        return np.asarray(points) @ self.rotation.T + self.translation

    def project(self, camera, points):
        return self.views.project(camera, self.world(points))

    def on_front(self, camera, pixels, depth=None):
        k, d, rv, t = self.views.cameras[camera]
        rot = cv2.Rodrigues(rv)[0]
        uv = cv2.undistortPoints(
            np.array(pixels, float).reshape(-1, 1, 2), k, d
        ).reshape(-1, 2)
        rays = np.column_stack((uv, np.ones(len(uv)))) @ rot @ self.rotation
        origin = (-rot.T @ t - self.translation) @ self.rotation
        z = self.size[2] if depth is None else depth
        return origin + rays * ((z - origin[2]) / rays[:, 2])[:, None]


def moved(p, axis, pivot, q, kind):
    axis = np.asarray(axis, float)
    if kind == "prismatic":
        return p + q * axis
    return Rotation.from_rotvec(q * axis).apply(p - pivot) + pivot


def select_motion(housing, landmark, bounds, states, *, tolerance=6):
    """One DOF, one phase per time shared across cameras. Never fit validation pixels."""
    lo, hi = map(np.asarray, bounds)
    training = [
        s
        for s in states
        if s["fit"] and s["check"] and set(s["fit"]).isdisjoint(s["check"])
    ]
    if len({s["ref"] for s in training}) < 2:
        return {
            "status": "appearance_only",
            "reason": "insufficient independent times or views",
        }
    eye = np.eye(3)
    centre = (lo + hi) / 2
    models = []
    for axis in range(3):
        models.append(
            ("prismatic", eye[axis], centre, float(np.linalg.norm(housing.size)))
        )
    for axis in [0, 1]:
        for edge, depth in itertools.product([lo, hi], [lo, hi]):
            pivot = centre.copy()
            pivot[1 - axis], pivot[2] = edge[1 - axis], depth[2]
            models.append(("revolute", eye[axis], pivot, np.pi))
    models.append(("revolute", eye[2], centre, np.pi))

    def error(kind, axis, pivot, q, rows):
        p = moved(landmark, axis, pivot, q, kind)
        return np.concatenate(
            [housing.project(c, [p])[0] - xy for c, xy in rows.items()]
        )

    baseline = rms(
        np.concatenate(
            [error("prismatic", eye[0], centre, 0, s["check"]) for s in training]
        )
    )
    scored = []
    for kind, axis, pivot, limit in models:
        qs, fit_err, check_err = [], [], []
        for s in training:

            def loss(q):
                return np.sum(error(kind, axis, pivot, q, s["fit"]) ** 2)

            grid = np.linspace(-limit, limit, 49)
            idx = np.argmin([loss(q) for q in grid])
            q = minimize_scalar(
                loss,
                bounds=(grid[max(idx - 1, 0)], grid[min(idx + 1, len(grid) - 1)]),
                method="bounded",
            ).x
            qs.append(float(q))
            fit_err.extend(error(kind, axis, pivot, q, s["fit"]))
            check_err.extend(error(kind, axis, pivot, q, s["check"]))
        # Refine a panel pin within the neighbourhood of the candidate edge.
        # Its depth and edge inset are independent of the visible trim thickness.
        if kind == "revolute" and axis[2] == 0:
            perpendicular = np.flatnonzero(axis == 0)
            margin = np.minimum(housing.size[perpendicular] * 0.09, 0.035)

            def apply(params):
                adjusted = pivot.copy()
                adjusted[perpendicular] += params[:2]
                return adjusted

            def cost(params):
                return np.concatenate(
                    [
                        error(kind, axis, apply(params), q, s["fit"])
                        for q, s in zip(params[2:], training)
                    ]
                )

            opt = least_squares(
                cost,
                [0.0, 0.0, *qs],
                bounds=(
                    np.r_[-margin, np.full(len(qs), -limit)],
                    np.r_[margin, np.full(len(qs), limit)],
                ),
            )
            pivot = apply(opt.x)
            qs = opt.x[2:].tolist()
            fit_err = np.concatenate(
                [error(kind, axis, pivot, q, s["fit"]) for s, q in zip(training, qs)]
            )
            check_err = np.concatenate(
                [error(kind, axis, pivot, q, s["check"]) for s, q in zip(training, qs)]
            )
        scored.append(
            dict(
                type=kind,
                axis=axis.tolist(),
                origin=pivot.tolist(),
                positions=qs,
                fit_px=rms(fit_err),
                heldout_px=rms(check_err),
            )
        )
    best = min(scored, key=lambda m: m["fit_px"])
    good = (
        max(best["fit_px"], best["heldout_px"]) <= tolerance
        and baseline > tolerance
        and best["heldout_px"] < baseline * 0.45
    )
    limits = [min(0.0, *best["positions"]), max(0.0, *best["positions"])]
    return {
        **best,
        "status": "verified" if good else "appearance_only",
        "limits": limits,
        "fixed_heldout_px": baseline,
        "reference_frames": [s["ref"] for s in training],
    }


def axial_motion(housing, bounds, rows, rest):
    """Test a centred pointer against a stationary facade in two calibrated views."""
    if not rows or rows[0]["ref"] != rest or len({s["ref"] for s in rows}) < 3:
        return {"status": "appearance_only", "reason": "no repeated phase observations"}
    low, high = bounds
    radius = min((high - low)[:2]) / 2
    center = (low + high) / 2
    center[2] = high[2]
    angles, errors, offsets = [], [], []
    reference = {}
    for row in rows:
        if not row["fit"] or not row["check"] or set(row["fit"]) & set(row["check"]):
            return {"status": "appearance_only", "reason": "independent view required"}
        groups = []
        for group in ("fit", "check"):
            phases = []
            for cam, endpoints in row[group].items():
                points = housing.on_front(cam, endpoints, center[2])
                vec = points[1, :2] - points[0, :2]
                if np.linalg.norm(vec) < radius * 0.65:
                    return {"status": "appearance_only", "reason": "pointer too short"}
                angle = np.arctan2(vec[1], vec[0])
                if row["ref"] == rest:
                    reference[cam] = angle
                if cam not in reference:
                    return {"status": "appearance_only", "reason": "missing rest view"}
                phases.append(np.angle(np.exp(1j * (angle - reference[cam]))))
                offsets.append(np.linalg.norm(points.mean(axis=0) - center) / radius)
            groups.append(np.angle(np.mean(np.exp(1j * np.array(phases)))))
        angles.append(float(groups[0]))
        errors.append(float(abs(np.angle(np.exp(1j * (groups[0] - groups[1]))))))
    passed = (
        max(errors) < np.deg2rad(15)
        and max(offsets) < 0.8
        and max(abs(v) for v in angles) > np.deg2rad(20)
    )
    return dict(
        type="revolute",
        axis=[0, 0, 1],
        origin=center.tolist(),
        positions=angles,
        limits=[min(0.0, *angles), max(0.0, *angles)],
        status="verified" if passed else "appearance_only",
        max_heldout_deg=float(np.rad2deg(max(errors))),
        max_center_offset_radii=float(max(offsets)),
        reference_frames=[s["ref"] for s in rows],
        phase_scope="Endpoint correspondence gives one observed arc. Full stops and turn count unknown.",
    )
