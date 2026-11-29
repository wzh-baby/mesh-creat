"""Test stored camera transform conventions using independent image correspondences."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tracking_spec import FIXED_CAMERAS, POLICY

cv2.setNumThreads(4)


def fixed_streams(audit, additional=()):
    names = (*audit.get("rig_color_streams", FIXED_CAMERAS), *additional)
    return [name for name in dict.fromkeys(names) if name in audit["streams"]]


def read_timestamps(base, stream):
    return np.loadtxt(
        base / "timestamps" / f"{stream}.csv", delimiter=",", skiprows=1,
        usecols=1, ndmin=1, dtype=np.float64,
    )


def sync_tolerance(audit):
    sync = audit["synchronization"]
    return sync.get("tolerance_ms", sync.get("provisional_tolerance_ms", 20))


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
    if any(item[1] is None or len(item[1]) < 2 for item in (a,b)):
        return np.empty((0,2)), np.empty((0,2))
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
    p.add_argument("--additional-cameras", nargs="+", default=[])
    a = p.parse_args()
    base = a.base
    audit = json.loads((base / "audit.json").read_text())
    cal = json.loads((base / "calibration.json").read_text())
    excluded = set(POLICY["excluded_cameras"])
    for name in a.additional_cameras:
        if name in excluded or not name.startswith("RGB_Camera") or name not in audit["streams"]:
            p.error(f"Unsupported additional fixed camera: {name}")
    streams = fixed_streams(audit, a.additional_cameras)
    if not streams or streams[0] != FIXED_CAMERAS[0]:
        raise ValueError("Missing calibration reference camera")
    ts = {s: read_timestamps(base, s) for s in streams}
    tolerance = sync_tolerance(audit)
    pairs = {s: [] for s in streams[1:]}
    bridge_pairs = {s: [] for s in a.additional_cameras}
    for ref in a.frames:
        if not 0 <= ref < len(ts[streams[0]]):
            continue
        f0 = features(read_frame(base, streams[0], ref, audit))
        t = ts[streams[0]][ref]
        decoded = {}
        for s in streams[1:]:
            idx = int(np.argmin(abs(ts[s] - t)))
            delta = float(ts[s][idx] - t)
            if abs(delta) > tolerance:
                continue
            decoded[s] = (idx, delta, features(read_frame(base, s, idx, audit)))
            xy0, xy1 = matches(f0, decoded[s][2])
            if not len(xy0):
                continue
            pairs[s].append(
                {"reference_frame": ref, "frame": idx, "delta_ms": delta, "p": xy0, "q": xy1}
            )
        if a.additional_cameras and "RGB_Camera0" in decoded:
            bridge_features = decoded["RGB_Camera0"][2]
            for s in set(a.additional_cameras) & decoded.keys():
                idx, delta, image_features = decoded[s]
                xy0, xy1 = matches(bridge_features, image_features)
                if len(xy0):
                    bridge_pairs[s].append(
                        {"reference_frame": ref, "frame": idx, "delta_ms": delta, "p": xy0, "q": xy1}
                    )
    K0, D0, _ = camera(cal, streams[0])
    results = {}
    selected = {"RGBD_0_color": np.eye(4)}
    for s in streams[1:]:
        K, D, c = camera(cal, s)
        if (not pairs[s] and not bridge_pairs.get(s)) or "extrinsics" not in c:
            results[s] = {"image_consistent": False, "reason": "missing calibration or synchronized matches"}
            continue
        raw = np.array(c["extrinsics"]["value"], float)
        candidates = {
            "stored_cam_to_RGBD0": raw,
            "inverse_stored_cam_to_RGBD0": np.linalg.inv(raw),
        }
        if s in ["RGB_Camera1", "RGB_Camera2"] and results.get("RGB_Camera0", {}).get("image_consistent"):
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
        def score(label, T, records_to_check, source_k, source_d, target_k, target_d):
            records = []
            for pair in records_to_check:
                e = epipolar(pair["p"], pair["q"], source_k, source_d, target_k, target_d, T)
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
            return {
                "candidate": label,
                "records": records,
                "median_score_px": float(np.median([r["median_epipolar_px"] for r in records])),
            }

        def passes(result, minimum_frames=1):
            return (
                len(result["records"]) >= minimum_frames
                and result["median_score_px"] < 3
                and all(r["matches"] >= 20 for r in result["records"])
            )

        scores = (
            [score(label, matrix, pairs[s], K0, D0, K, D) for label, matrix in candidates.items()]
            if pairs[s] else []
        )
        best = min(
            scores, key=lambda r: r["median_score_px"],
            default={"candidate": "stored_cam_to_RGBD0", "median_score_px": float("inf"), "records": []},
        )
        basis = streams[0]
        if (
            not passes(best)
            and len(bridge_pairs.get(s, ())) >= 2
            and results.get("RGB_Camera0", {}).get("image_consistent")
        ):
            bridge_camera = "RGB_Camera0"
            bridge_k, bridge_d, _ = camera(cal, bridge_camera)
            relative = np.linalg.inv(selected[bridge_camera])
            alternatives = {
                f"RGB0_verified_{label}": matrix for label, matrix in candidates.items()
            }
            based_on_bridge = [
                score(label, relative @ matrix, bridge_pairs[s], bridge_k, bridge_d, K, D)
                for label, matrix in alternatives.items()
            ]
            scores.extend(based_on_bridge)
            bridge_best = min(based_on_bridge, key=lambda item: item["median_score_px"])
            if passes(bridge_best, minimum_frames=2):
                best = bridge_best
                basis = bridge_camera
                candidates.update(alternatives)
        selected[s] = candidates[best["candidate"]]
        results[s] = {
            "selected_convention": best["candidate"],
            "camera_to_RGBD0": selected[s].tolist(),
            "image_consistent": passes(best),
            "verification_camera": basis,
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
