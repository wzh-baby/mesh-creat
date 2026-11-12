"""Test stored camera transform conventions using independent image correspondences."""

from tracking_spec import FIXED_CAMERAS

import argparse, json
from pathlib import Path
import cv2, numpy as np

cv2.setNumThreads(4)


def read_frame(base, stream, index, audit):
    cached = base / "frames" / stream / f"{index:06}.jpg"
    if cached.exists():
        return cv2.imread(str(cached))
    cached = base / "validation_frame_cache" / stream / f"{index:06}.png"
    if cached.exists():
        return cv2.imread(str(cached))
    cap = cv2.VideoCapture(audit["streams"][stream]["video"])
    for _ in range(index + 1):
        ok, image = cap.read()
    cap.release()
    if not ok:
        raise ValueError((stream, index))
    cached.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cached), image)
    return image


def camera(cal, stream):
    c = cal[stream[:-6]]["color"] if stream.endswith("_color") else cal[stream]["rgb"]
    return (
        np.asarray(c["intrinsics"]["value"], float),
        np.asarray(json.loads(c["intrinsics"]["attrs"]["distortion"]), float),
        c,
    )


def features(image):
    scale = min(1.0, 1600 / image.shape[1])
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale)
    kp, desc = cv2.SIFT_create(
        nfeatures=10000, contrastThreshold=0.008
    ).detectAndCompute(gray, None)
    return np.array([k.pt for k in kp]) / scale, desc


def matches(a, b):
    bf = cv2.BFMatcher()
    ab = {
        m.queryIdx: m.trainIdx
        for m, n in bf.knnMatch(a[1], b[1], k=2)
        if m.distance < 0.72 * n.distance
    }
    ba = {
        m.queryIdx: m.trainIdx
        for m, n in bf.knnMatch(b[1], a[1], k=2)
        if m.distance < 0.72 * n.distance
    }
    pairs = [(i, j) for i, j in ab.items() if ba.get(j) == i]
    return a[0][[i for i, j in pairs]], b[0][[j for i, j in pairs]]


def epipolar(p, q, K0, D0, K1, D1, cam_to_ref):
    T = np.linalg.inv(cam_to_ref)
    R, t = T[:3, :3], T[:3, 3]
    skew = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(K1).T @ skew @ R @ np.linalg.inv(K0)
    p = cv2.undistortPoints(p[:, None, :], K0, D0, P=K0)[:, 0, :]
    q = cv2.undistortPoints(q[:, None, :], K1, D1, P=K1)[:, 0, :]
    x = np.c_[p, np.ones(len(p))]
    y = np.c_[q, np.ones(len(q))]
    a = x @ F.T
    b = y @ F
    e = np.abs(np.sum(y * a, axis=1))
    return e * np.sqrt(1 / (a[:, :2] ** 2).sum(1) + 1 / (b[:, :2] ** 2).sum(1))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--frames", type=int, nargs="+", default=[45, 180])
    a = p.parse_args()
    base = a.base
    audit = json.loads((base / "audit.json").read_text())
    cal = json.loads((base / "calibration.json").read_text())
    streams = list(FIXED_CAMERAS)
    ts = {
        s: np.loadtxt(
            base / "timestamps" / f"{s}.csv", delimiter=",", skiprows=1, dtype=np.int64
        )[:, 1]
        for s in streams
    }
    pairs = {s: [] for s in streams[1:]}
    for ref in a.frames:
        f0 = features(read_frame(base, streams[0], ref, audit))
        t = ts[streams[0]][ref]
        for s in streams[1:]:
            idx = int(np.argmin(abs(ts[s] - t)))
            delta = int(ts[s][idx] - t)
            if abs(delta) > 20:
                continue
            xy0, xy1 = matches(f0, features(read_frame(base, s, idx, audit)))
            pairs[s].append(
                dict(reference_frame=ref, frame=idx, delta_ms=delta, p=xy0, q=xy1)
            )
    K0, D0, _ = camera(cal, streams[0])
    results = {}
    selected = {"RGBD_0_color": np.eye(4)}
    for s in streams[1:]:
        K, D, c = camera(cal, s)
        raw = np.array(c["extrinsics"]["value"], float)
        candidates = {
            "stored_cam_to_RGBD0": raw,
            "inverse_stored_cam_to_RGBD0": np.linalg.inv(raw),
        }
        if s in ["RGB_Camera1", "RGB_Camera2"]:
            bridge = selected["RGB_Camera0"]
            candidates.update(
                {
                    "RGB0_bridge_times_stored": bridge @ raw,
                    "RGB0_bridge_times_inverse_stored": bridge @ np.linalg.inv(raw),
                    "stored_times_RGB0_bridge": raw @ bridge,
                    "inverse_stored_times_RGB0_bridge": np.linalg.inv(raw) @ bridge,
                }
            )
        scores = []
        for label, T in candidates.items():
            records = []
            for pair in pairs[s]:
                e = epipolar(pair["p"], pair["q"], K0, D0, K, D, T)
                records.append(
                    {
                        "reference_frame": pair["reference_frame"],
                        "frame": pair["frame"],
                        "delta_ms": pair["delta_ms"],
                        "matches": len(e),
                        "median_epipolar_px": float(np.median(e)),
                        "fraction_within_2px": float(np.mean(e < 2)),
                        "fraction_within_5px": float(np.mean(e < 5)),
                    }
                )
            scores.append(
                {
                    "candidate": label,
                    "records": records,
                    "median_score_px": float(
                        np.median([r["median_epipolar_px"] for r in records])
                    ),
                }
            )
        best = min(scores, key=lambda r: r["median_score_px"])
        selected[s] = candidates[best["candidate"]]
        results[s] = {
            "selected_convention": best["candidate"],
            "camera_to_RGBD0": selected[s].tolist(),
            "image_consistent": best["median_score_px"] < 3
            and all(r["matches"] >= 20 for r in best["records"]),
            "candidates": scores,
        }
        print(s, best, flush=True)
    output = base / "cross_camera_calibration"
    output.mkdir(exist_ok=True)
    (output / "transform_convention_check.json").write_text(
        json.dumps(results, indent=2)
    )
    (output / "camera_to_RGBD0.json").write_text(
        json.dumps({s: T.tolist() for s, T in selected.items()}, indent=2)
    )
    for s, items in pairs.items():
        for row in items:
            np.savez_compressed(
                output / f'{s}_ref{row["reference_frame"]}.npz',
                source_pixels=row["p"],
                target_pixels=row["q"],
            )


if __name__ == "__main__":
    main()
