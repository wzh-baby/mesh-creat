"""Reconstruct a reviewed metric radial profile from registered recording observations."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from calibrated_geometry import write_asset
from photo_bake import View
from photo_views import landmarks, register_frame
from reviewed_metric_geometry import revolved_mesh

ROOT = Path(__file__).resolve().parents[1]


def image_mask(path, shape):
    mask = cv2.imread(str(ROOT / path), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != shape:
        raise ValueError(f"Missing observation mask or incompatible resolution: {path}")
    return mask != 0


def axial_pose(observation, length):
    z = np.asarray(observation["axis_camera"], dtype=float)
    z /= np.linalg.norm(z)
    tip = np.asarray(observation["tip_camera_m"])
    # A revolved profile has an arbitrary roll origin. Place its front at
    # the photographed side so the actual observed print is the front view.
    y = tip - (tip @ z) * z
    if np.linalg.norm(y) < 1e-5:
        candidate = np.eye(3)[np.argmin(abs(z))]
        y = candidate - (candidate @ z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x, y, z))
    pose[:3, 3] = tip - length * z
    if not np.isfinite(pose).all() or pose[2, 3] <= 0:
        raise ValueError("Invalid registered profile pose")
    return pose


def silhouette(view, observed, usable):
    rendered = view.owner >= 0
    both = observed & rendered & usable
    union = (observed | rendered) & usable
    return float(np.sum(both) / max(1, np.sum(union)))


def color_fallback(mesh, view, length):
    """Complete unseen patches with the measured low-frequency color by height."""
    yy, xx = np.where((view.core == 0) & (view.valid["*"] != 0))
    pixels = np.c_[xx, yy, np.ones(len(yy))]
    rays = pixels @ np.linalg.inv(view.K).T
    pose = view.camera_from_asset
    xyz = (rays * view.depth[yy, xx, None] - pose[:3, 3]) @ pose[:3, :3]
    z = xyz[:, 2]
    stations = np.linspace(0, length, 65)
    measured = view.image[yy, xx]
    colors = []
    for station in stations:
        active = abs(z - station) <= length / 65
        colors.append(
            np.median(measured[active], axis=0) if active.any() else [np.nan] * 3
        )
    colors = np.asarray(colors)
    valid = np.isfinite(colors[:, 0])
    if valid.sum() < 8:
        raise ValueError("Insufficient color samples to complete the radial profile")

    def paint(ids, bary, pts):
        if pts is None:
            pts = np.einsum("ij,ijk->ik", bary, mesh.triangles[ids])
        rgba = np.full((len(ids), 4), 255, np.uint8)
        rgba[:, :3] = (
            np.column_stack(
                [
                    np.interp(pts[:, 2], stations[valid], colors[valid, channel])
                    for channel in range(3)
                ]
            )
            .round()
            .astype(np.uint8)
        )
        return rgba, np.zeros(len(ids), bool)

    return paint


def run(config, review):
    folder = config.parent
    frames = json.loads((folder.parent / "recording.json").read_text())["frames"]
    rows = {(row["camera"], row["frame"]): row for row in frames}
    z = np.asarray(review["height_m"], dtype=float)
    r = np.asarray(review["radius_m"], dtype=float)
    if (
        z.ndim != 1
        or z.size < 5
        or r.shape != z.shape
        or not np.isfinite(z).all()
        or not np.isfinite(r).all()
        or z[0] != 0
        or np.any(np.diff(z) <= 0)
        or np.any(r <= 0)
    ):
        raise ValueError("Invalid metric radial profile stations")
    mesh = revolved_mesh(z, r, sides=96)
    if not mesh.is_volume:
        raise ValueError("Registered radial profile is not a closed solid")

    checks, appearance, bank = [], [], []
    used = set()
    for observation in review["observations"]:
        key = (observation["camera"], observation["frame"])
        if key in used or observation["role"] not in {"anchor", "texture", "check"}:
            raise ValueError(
                f"Repeated profile observation or unsupported role at {key}"
            )
        used.add(key)
        row = rows[key]
        im = cv2.cvtColor(cv2.imread(row["rgb"]), cv2.COLOR_BGR2RGB)
        observed = image_mask(observation["mask"], im.shape[:2])
        blocked = (
            image_mask(observation["unknown_mask"], im.shape[:2])
            if observation.get("unknown_mask")
            else np.zeros_like(observed)
        )
        valid = cv2.erode(
            (observed & ~blocked).astype("uint8") * 255, np.ones((5, 5), "uint8")
        )
        pose = axial_pose(observation, z[-1])
        view = View(
            str(row["camera"]),
            row["frame"],
            im,
            np.asarray(row["intrinsics"]),
            pose,
            valid={"*": valid},
        )
        view.prepare({"body": mesh})
        iou = silhouette(view, observed, ~blocked)
        eye = -(pose[:3, 3] + 0.5 * z[-1] * pose[:3, 2])
        cosine = eye @ pose[:3, 2] / np.linalg.norm(eye)
        info = dict(
            camera=row["camera"],
            frame=row["frame"],
            role=observation["role"],
            silhouette_iou=iou,
            angle_to_axis_deg=float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))),
            texture_status="not_requested",
        )
        if observation["role"] == "anchor":
            if appearance or iou < 0.85:
                raise ValueError(
                    f"Invalid registered color anchor, silhouette IoU {iou:.3f}"
                )
            appearance.append(view)
            bank.append(landmarks(view, (view.core == 0) & (valid > 0)))
            info["texture_status"] = "anchor"
        elif observation["role"] == "texture":
            if not bank:
                raise ValueError("The registered color anchor must come first")
            fit = register_frame(im, view.K, bank, valid)
            info["texture_status"] = "insufficient_roll_evidence"
            if fit:
                m, _, metrics = fit
                if (
                    m[:3, 2] @ pose[:3, 2] > 0.97
                    and np.linalg.norm(m[:3, 3] - pose[:3, 3]) < 0.022
                ):
                    view.camera_from_asset = m
                    view.prepare({"body": mesh})
                    if silhouette(view, observed, ~blocked) >= 0.83:
                        appearance.append(view)
                        bank.append(landmarks(view, (view.core == 0) & (valid > 0)))
                        info.update(metrics, texture_status="verified")
        checks.append(info)

    held = [record for record in checks if record["role"] == "check"]
    if (
        not appearance
        or len(held) < 2
        or min(row["silhouette_iou"] for row in held) < 0.78
    ):
        raise ValueError(
            f"Registered profile fails independent silhouette validation: {held}"
        )
    anchor = next(row for row in checks if row["role"] == "anchor")
    if (
        max(abs(row["angle_to_axis_deg"] - anchor["angle_to_axis_deg"]) for row in held)
        < 20
    ):
        raise ValueError(
            "Registered profile requires a held-out view from a distinct axial angle"
        )
    write_asset(
        folder,
        mesh,
        appearance,
        {
            "operator": "registered_radial_profile",
            "dimensions_m": mesh.extents.tolist(),
            "reference": {
                **review["reference"],
                "observations": [
                    {k: row[k] for k in ("camera", "frame", "mask")}
                    for row in review["observations"]
                ],
            },
            "geometry_verification": checks,
            "appearance_policy": "registered RGB, unobserved colors completed by height without printing",
        },
        fallback=color_fallback(mesh, appearance[0], z[-1]),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), json.loads(sys.argv[2]))
