"""Project calibrated views and estimate the recording support plane."""

import cv2
import numpy as np


def project(row, points):
    mat = np.asarray(row["world_to_camera"])
    xyz = points @ mat[:3, :3].T + mat[:3, 3]
    pix = xyz @ np.asarray(row["intrinsics"]).T
    return pix[:, :2] / pix[:, 2:], xyz[:, 2]


def triangulate(rows, centres):
    equations = []
    for row, uv in zip(rows, centres):
        proj = np.asarray(row["intrinsics"]) @ np.asarray(row["world_to_camera"])[:3]
        equations.extend([uv[0] * proj[2] - proj[0], uv[1] * proj[2] - proj[1]])
    x = np.linalg.svd(equations)[2][-1]
    return x[:3] / x[3]


def support_normal(row, image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(float)
    h, w = image.shape[:2]
    patch = lab[h // 5 : 3 * h // 4, w // 4 : 3 * w // 4]
    bins = (patch[:, :, 1] // 5) * 64 + patch[:, :, 2] // 5
    color = np.median(
        patch[bins == np.bincount(bins.astype(int).ravel()).argmax()], axis=0
    )
    table = (
        (np.linalg.norm(lab[:, :, 1:] - color[1:], axis=2) < 10)
        & (abs(lab[:, :, 0] - color[0]) < 48)
    ).astype("uint8")
    cs = cv2.findContours(table, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    quad = cv2.approxPolyDP(hull, 0.025 * cv2.arcLength(hull, True), True).reshape(
        -1, 2
    )
    if len(quad) != 4:
        raise ValueError(
            "Could not establish the support plane axes from a calibrated rectangular tabletop"
        )
    dirs = np.c_[quad, np.ones(4)] @ np.linalg.inv(row["intrinsics"]).T
    lines = np.cross(dirs, np.roll(dirs, -1, axis=0))
    normal = np.cross(np.cross(lines[0], lines[2]), np.cross(lines[1], lines[3]))
    normal *= -1 if normal[2] > 0 else 1
    return normal @ np.asarray(row["world_to_camera"])[:3, :3] / np.linalg.norm(normal)


def stereo_support_normal(episode, row):
    """Fit the dominant central support plane when its outline leaves the frame."""
    import json
    from check_camera_frames import read_timestamps, sync_tolerance

    camera = row["camera"].removesuffix("_color")
    calibration = json.loads((episode / "calibration.json").read_text())[camera]
    inner = calibration.get("inner_extrinsic", {})
    if not {"left_to_color", "left_to_right"} <= inner.keys():
        raise ValueError("Missing stereo baseline for support plane measurement")
    audit = json.loads((episode / "audit.json").read_text())
    images, cameras = [], []
    for side in ("left", "right"):
        stream = f"{camera}_{side}"
        if not audit["streams"][stream]["frame_timestamp_count_match"]:
            raise ValueError(f"Unaligned stereo frames for {stream}")
        ts = read_timestamps(episode, stream)
        if abs(ts[0] - read_timestamps(episode, row["camera"])[0]) > sync_tolerance(audit):
            raise ValueError("Unsynchronized stereo support views")
        images.append(cv2.imread(str(episode / "first_frames" / f"{stream}.png"), cv2.IMREAD_GRAYSCALE))
        intr = calibration[side]["intrinsics"]
        cameras.append((np.array(intr["value"]), np.array(json.loads(intr["attrs"]["distortion"]))))
    h, w = images[0].shape
    transform = np.asarray(inner["left_to_right"])
    left_r, right_r, left_p, right_p, q, _, _ = cv2.stereoRectify(
        *cameras[0], *cameras[1], (w, h), transform[:3, :3].copy(), transform[:3, 3:].copy(),
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
    )
    rectified = []
    for img, cam, rot, proj in zip(images, cameras, (left_r, right_r), (left_p, right_p)):
        maps = cv2.initUndistortRectifyMap(*cam, rot, proj, (w, h), cv2.CV_32FC1)
        rectified.append(cv2.remap(img, *maps, cv2.INTER_LINEAR))
    disparity_range = max(16, (w // 6) // 16 * 16)
    forward_min = 0 if right_p[0, 3] < 0 else -disparity_range
    disparities = []
    for index, minimum in enumerate((forward_min, -forward_min - disparity_range)):
        matcher = cv2.StereoSGBM_create(minimum, disparity_range, 5, P1=200, P2=800,
                                        uniquenessRatio=10, speckleWindowSize=50, speckleRange=2)
        disparities.append(matcher.compute(rectified[index], rectified[1-index]).astype("f") / 16)
    y, x = np.mgrid[h//5:4*h//5:8, w//5:4*w//5:8]
    d = disparities[0][y, x]
    xr = np.rint(x - d).astype(int)
    valid = (xr >= 0) & (xr < w) & (d > forward_min)
    valid &= abs(d + disparities[1][y, xr.clip(0, w-1)]) < 1
    pixels = np.column_stack((x[valid], y[valid], d[valid], np.ones(valid.sum())))
    points = pixels @ q.T
    points = points[abs(points[:, 3]) > 1e-8]
    xyz = (points[:, :3] / points[:, 3:]) @ left_r
    xyz = xyz[xyz[:, 2] > 0]
    if len(xyz) < 30:
        raise ValueError("Insufficient verified stereo correspondences for support plane")
    rng = np.random.default_rng(42)
    best = np.zeros(len(xyz), dtype=bool)
    for _ in range(160):
        a, b, c = xyz[rng.choice(len(xyz), 3, replace=False)]
        n = np.cross(b - a, c - a)
        inliers = abs((xyz - a) @ n) < 0.006 * np.linalg.norm(n)
        if inliers.sum() > best.sum():
            best = inliers
    pts = xyz[best]
    if len(pts) < max(30, len(xyz) // 2):
        raise ValueError("No dominant measured stereo support plane")
    _, spread, axes = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
    if spread[1] / np.sqrt(len(pts)) < 0.025:
        raise ValueError("Stereo plane support is too localized")
    normal = axes[-1]
    if normal @ pts.mean(0) > 0:
        normal = -normal
    return np.asarray(row["world_to_camera"])[:3, :3].T @ np.array(inner["left_to_color"])[:3, :3] @ normal


def on_plane(row, uv, normal, level):
    mat = np.asarray(row["world_to_camera"])
    origin = -mat[:3, :3].T @ mat[:3, 3]
    rays = (
        np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(row["intrinsics"]).T @ mat[:3, :3]
    )
    return origin + rays * ((level - origin @ normal) / (rays @ normal))[:, None]
