"""Register individual RGB observations against object-space surface landmarks."""

import cv2
import numpy as np


def features(image, mask=None):
    points, desc = cv2.SIFT_create(
        nfeatures=4500, contrastThreshold=0.012
    ).detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), mask)
    return np.asarray([p.pt for p in points], np.float32).reshape(-1, 2), desc


def landmarks(view, mask):
    mask = cv2.erode(mask.astype("uint8"), np.ones((5, 5), "uint8"))
    # Detect on an enlarged object crop to bridge fixed wide-angle and wrist
    # close-ups. Return every keypoint in original camera pixel coordinates.
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    x0 = max(0, xs.min() - 5)
    x1 = min(mask.shape[1], xs.max() + 6)
    y0 = max(0, ys.min() - 5)
    y1 = min(mask.shape[0], ys.max() + 6)
    scale = float(np.clip(850 / max(x1 - x0, y1 - y0), 1.0, 2.5))
    crop = view.image[y0:y1, x0:x1]
    region = mask[y0:y1, x0:x1]
    uv, desc = features(
        cv2.resize(crop, None, fx=scale, fy=scale),
        cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST),
    )
    uv = (uv + 0.5) / scale - 0.5 + [x0, y0]
    if desc is None:
        return None
    x, y = np.rint(uv).astype(int).T
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(view.K).T
    xyz = (
        rays * view.depth[y, x, None] - view.camera_from_asset[:3, 3]
    ) @ view.camera_from_asset[:3, :3]
    return xyz, desc


def register_frame(image, K, bank, mask=None):
    uv, desc = features(image, mask)
    if desc is None or len(uv) < 16:
        return None
    matcher = cv2.BFMatcher()
    candidates = {}
    for reference in bank:
        if reference is None:
            continue
        xyz, keys = reference
        for pair in matcher.knnMatch(keys, desc, k=2):
            if len(pair) != 2:
                continue
            m, n = pair
            if m.distance >= 0.75 * n.distance:
                continue
            if m.trainIdx not in candidates or m.distance < candidates[m.trainIdx][0]:
                candidates[m.trainIdx] = (m.distance, xyz[m.queryIdx])
    if len(candidates) < 16:
        return None
    ix = np.array(sorted(candidates))
    world = np.array([candidates[i][1] for i in ix])
    pixels = uv[ix]
    return checked_pose(world, pixels, K, image.shape[:2])


def checked_pose(world, pixels, K, shape):
    if len(world) < 12:
        return None
    order = np.random.default_rng(618).permutation(len(world))
    hold, train = order[::4], np.delete(order, np.arange(0, len(order), 4))
    ok, r, t, inliers = cv2.solvePnPRansac(
        world[train],
        pixels[train],
        K,
        None,
        flags=cv2.SOLVEPNP_EPNP,
        iterationsCount=1500,
        reprojectionError=3.5,
    )
    if not ok or inliers is None or len(inliers) < 9:
        return None
    subset = train[inliers.ravel()]
    r, t = cv2.solvePnPRefineLM(world[subset], pixels[subset], K, None, r, t)
    xy = cv2.projectPoints(world, r, t, K, None)[0][:, 0]
    error = np.linalg.norm(xy - pixels, axis=1)
    checked = hold[error[hold] <= 4]
    if len(checked) < 3 or len(checked) < len(hold) * 0.25:
        return None
    good = np.r_[subset, checked]
    mat = np.eye(4)
    mat[:3, :3] = cv2.Rodrigues(r)[0]
    mat[:3, 3] = t.ravel()
    if (world[good] @ mat[2, :3] + mat[2, 3] <= 0).any():
        return None
    hull = cv2.convexHull(pixels[good])
    if cv2.contourArea(hull) < 250 or np.min(np.ptp(pixels[good], axis=0)) < 16:
        return None
    support = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(support, hull.round().astype("int32"), 255)
    return (
        mat,
        support,
        {
            "fit_inliers": len(subset),
            "checked_inliers": len(checked),
            "median_check_error_px": float(np.median(error[checked])),
        },
    )


def conservative_support(view, references, parts):
    """Remove foreground not confirmed in any registered observation of the same part."""
    permitted = view.valid["*"].copy()
    result = np.zeros_like(permitted)
    for index, name in enumerate(parts):
        y, x = np.where((view.owner == index) & (permitted != 0))
        if not len(y):
            continue
        rays = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(view.K).T
        mat = view.camera_from_asset @ view.poses.get(name, np.eye(4))
        pts = (rays * view.depth[y, x, None] - mat[:3, 3]) @ mat[:3, :3]
        verified = np.zeros(len(x), bool)
        for ref in references:
            uv, z = ref.coords(pts, name)
            a, b = (
                np.clip(uv.round(), [0, 0], np.array(ref.image.shape[1::-1]) - 1)
                .astype(int)
                .T
            )
            allowed = (ref.owner[b, a] == index) & (
                abs(z - ref.depth[b, a]) < 0.004 * np.maximum(z, 0.01)
            )
            for key in ("*", name):
                if key in ref.valid:
                    allowed &= ref.valid[key][b, a] != 0
            diff = np.max(abs(ref.image[b, a].astype(int) - view.image[y, x]), axis=1)
            verified |= allowed & (diff < 48)
        result[y[verified], x[verified]] = 255
    view.valid["*"] = cv2.erode(result, np.ones((3, 3), np.uint8))
