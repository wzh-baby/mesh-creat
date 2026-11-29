"""Recover missing stereo extrinsics and test depth; never edits input HDF5.

Uses the local DataAudit recovery algorithm with disjoint temporal fit/validation.
Depth scale inherits left_to_color, assumed metres; no measured scale target.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

import cv2
import h5py
import numpy as np
from PIL import Image

from inspect_episode import dump, read_json_dataset, sheet


def decode(path, indices):
    cap = cv2.VideoCapture(str(path))
    wanted = set(map(int, indices))
    images = {}
    for i in range(max(wanted) + 1):
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"Decode failed: {path}, frame {i}")
        if i in wanted:
            images[i] = image
    cap.release()
    return images


def sample_depth(c, T, left, right):
    size = c["left"]["size"]
    Rl, Rr, Pl, Pr, Q, _, _ = cv2.stereoRectify(
        c["left"]["K"],
        c["left"]["D"],
        c["right"]["K"],
        c["right"]["D"],
        size,
        T[:3, :3].copy(),
        T[:3, 3].reshape(3, 1).copy(),
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )
    if Pr[0, 3] >= 0:
        raise ValueError("Unexpected stereo baseline direction")
    rect = []
    for name, im, R, P in [("left", left, Rl, Pl), ("right", right, Rr, Pr)]:
        mx, my = cv2.initUndistortRectifyMap(
            c[name]["K"], c[name]["D"], R, P[:3, :3], size, cv2.CV_32FC1
        )
        rect.append(
            cv2.remap(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), mx, my, cv2.INTER_LINEAR)
        )
    settings = dict(
        numDisparities=128,
        blockSize=5,
        P1=8 * 25,
        P2=32 * 25,
        disp12MaxDiff=1,
        uniquenessRatio=12,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    d = (
        cv2.StereoSGBM_create(minDisparity=0, **settings)
        .compute(*rect)
        .astype(np.float32)
        / 16
    )
    dr = (
        cv2.StereoSGBM_create(minDisparity=-128, **settings)
        .compute(rect[1], rect[0])
        .astype(np.float32)
        / 16
    )
    yy, xx = np.indices(d.shape)
    xr = np.rint(xx - d).astype(int)
    inside = (xr >= 0) & (xr < d.shape[1])
    sampled = dr[yy, np.clip(xr, 0, d.shape[1] - 1)]
    lr = inside & (d > 0) & (sampled > -128) & (sampled < 0) & (abs(d + sampled) <= 1)
    xyz = cv2.reprojectImageTo3D(d, Q)
    valid = (
        lr & np.isfinite(xyz).all(axis=2) & (xyz[:, :, 2] > 0.2) & (xyz[:, :, 2] < 3)
    )
    # Undo left rectification, then transform into the original color camera.
    points = xyz[valid] @ Rl
    transform = c["left_to_color"]
    colored = points @ transform[:3, :3].T + transform[:3, 3]
    colored = colored[
        np.isfinite(colored).all(axis=1) & (colored[:, 2] > 0.2) & (colored[:, 2] < 3)
    ]
    w, h = c["color"]["size"]
    zbuffer = np.full(h * w, np.inf, dtype=np.float32)
    if len(colored):
        uv = cv2.projectPoints(
            colored.astype(np.float64),
            np.zeros(3),
            np.zeros(3),
            c["color"]["K"],
            c["color"]["D"],
        )[0][:, 0]
        uv = np.rint(uv).astype(int)
        keep = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        np.minimum.at(zbuffer, uv[keep, 1] * w + uv[keep, 0], colored[keep, 2])
    zbuffer[~np.isfinite(zbuffer)] = 0
    return zbuffer.reshape(h, w), d, valid, rect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-calibration", type=Path)
    parser.add_argument(
        "--cameras",
        nargs="+",
        choices=["RGBD_0", "RGBD_1"],
        default=["RGBD_0", "RGBD_1"],
        help="Stereo camera groups to process",
    )
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 126, 189])
    parser.add_argument(
        "--recovery-source",
        type=Path,
        help="DataAudit source directory (src/), if not installed in this environment",
    )
    args = parser.parse_args()
    if args.recovery_source:
        sys.path.insert(0, str(args.recovery_source.resolve()))
    try:
        from dataaudit.depth import calibration as recovery
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] == "dataaudit":
            parser.error("Install DataAudit or pass --recovery-source /path/to/DataAudit/src")
        raise

    recover = recovery.recover
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    args.output.mkdir(parents=True, exist_ok=False)
    original_fit_pose = recovery.fit_pose
    fit_count = 0

    def diagnostic_fit_pose(points, pixels, calibration):
        nonlocal fit_count
        np.savez_compressed(
            args.output / f"pnp_input_{fit_count}.npz",
            points=points,
            pixels=pixels,
            K=calibration["K"],
            D=calibration["D"],
        )
        fit_count += 1
        return original_fit_pose(points, pixels, calibration)

    recovery.fit_pose = diagnostic_fit_pose
    source_hash = hashlib.sha256(args.source.read_bytes()).hexdigest()
    recovery_code = Path(recovery.__file__).resolve()
    report = {
        "source_sha256": source_hash,
        "recovery_code": str(recovery_code),
        "recovery_code_sha256": hashlib.sha256(recovery_code.read_bytes()).hexdigest(),
        "scale_status": "inherits stored left_to_color; translation assumed metres, not independently measured",
        "method_reference": "https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html",
        "cameras": {},
    }
    audit_path = args.episode / "audit.json"
    streams = json.loads(audit_path.read_text())["streams"] if audit_path.is_file() else {}
    all_previews = []
    with h5py.File(args.source, "r") as f:
        for cam in dict.fromkeys(args.cameras):
            folder = args.output / cam
            folder.mkdir()
            g = f["dataset/observation/image/" + cam]
            c, maps, images = {}, {}, {}
            ref = g["timestamp"][:]
            indices = np.linspace(0, len(ref) - 1, 12).astype(int).tolist()
            probes = [i for i in args.frames if 0 <= i < len(ref)]
            ambiguous_reference = np.zeros(len(ref), dtype=bool)
            for name in ["left", "right", "color"]:
                node = g[name + "/intrinsics"]
                c[name] = {
                    "K": np.asarray(node, dtype=float),
                    "D": np.asarray(json.loads(node.attrs["distortion"]), dtype=float),
                    "size": (int(node.attrs["width"]), int(node.attrs["height"])),
                }
                ts = g["timestamp" if name == "color" else name + "_timestamp"][:]
                if np.any(np.diff(ts) < 0):
                    raise ValueError(
                        "Decreasing timestamps require explicit resynchronization"
                    )
                pos = np.searchsorted(ts, ref)
                lo, hi = np.clip(pos - 1, 0, len(ts) - 1), np.clip(pos, 0, len(ts) - 1)
                idx = np.where(abs(ts[lo] - ref) <= abs(ts[hi] - ref), lo, hi)
                delta = ts[idx] - ref
                duplicate_values = ts[np.r_[False, np.diff(ts) == 0]]
                ambiguous_reference |= np.isin(ts[idx], duplicate_values)
                ambiguous_reference |= abs(delta) > 5
                maps[name] = {
                    "source_indices": idx.tolist(),
                    "sync_delta_ms": delta.tolist(),
                }
                wanted = idx[sorted(set(indices + probes))]
                stream_name = f"{cam}_{name}"
                path = streams.get(stream_name, {}).get("video", args.episode / "videos" / f"{stream_name}.mkv")
                images[name] = decode(path, wanted)
            # Repeated stereo timestamps cannot identify a unique pair. Keep the raw
            # arrays intact and exclude those reference frames from all estimates.
            indices = [i for i in indices if not ambiguous_reference[i]]
            skipped_probes = [i for i in probes if ambiguous_reference[i]]
            probes = [i for i in probes if not ambiguous_reference[i]]
            dump(
                folder / "timestamp_pairing.json",
                {
                    "ambiguous_reference_frames": np.flatnonzero(
                        ambiguous_reference
                    ).tolist(),
                    "skipped_requested_frames": skipped_probes,
                },
            )
            c["left_to_color"] = np.asarray(
                read_json_dataset(g["inner_extrinsic"])["left_to_color"], dtype=float
            )
            dump(folder / "input_calibration.json", c)
            try:
                if args.reuse_calibration:
                    cached_report = json.loads(
                        (args.reuse_calibration / "report.json").read_text()
                    )
                    if (
                        cached_report["recovery_code_sha256"]
                        != report["recovery_code_sha256"]
                    ):
                        raise ValueError("Cached recovery code hash mismatch")
                    result = json.loads(
                        (
                            args.reuse_calibration
                            / cam
                            / "estimated_stereo_calibration.json"
                        ).read_text()
                    )
                    if (
                        result["source_sha256"] != source_hash
                        or result["camera"] != cam
                        or not np.array_equal(
                            result["left_to_color"], c["left_to_color"]
                        )
                    ):
                        raise ValueError("Cached calibration source mismatch")
                    dump(folder / "estimated_stereo_calibration.json", result)
                else:
                    result = recover(
                        args.source,
                        cam,
                        folder / "estimated_stereo_calibration.json",
                        c=c,
                        maps=maps,
                        indices=indices,
                        images=images,
                        source_hash=source_hash,
                        workers=2,
                        cpu_threads=4,
                    )
                report["cameras"][cam] = {"calibration": result, "depth_samples": []}
                if not result["accepted"]:
                    print(
                        cam,
                        "Calibration rejected; no metric depth generated",
                        flush=True,
                    )
                    continue
                T = np.asarray(result["left_to_right"])
                for i in probes:
                    left, right, color = [
                        images[s][maps[s]["source_indices"][i]]
                        for s in ["left", "right", "color"]
                    ]
                    depth, disparity, valid, rect = sample_depth(c, T, left, right)
                    np.savez_compressed(
                        folder / f"frame_{i:06d}.npz",
                        color_depth=depth,
                        color_valid=depth > 0,
                        disparity_rectified=disparity,
                        stereo_valid=valid,
                        timestamp=ref[i],
                        color_frame_index=i,
                    )
                    positive = depth[depth > 0]
                    stats = {
                        "frame_index": i,
                        "timestamp": ref[i].item(),
                        "color_valid_fraction": float(np.mean(depth > 0)),
                        "stereo_valid_fraction": float(np.mean(valid)),
                        "depth_p10_p50_p90_assumed_m": (
                            np.percentile(positive, [10, 50, 90]).tolist()
                            if len(positive)
                            else []
                        ),
                    }
                    report["cameras"][cam]["depth_samples"].append(stats)
                    scale = np.clip((depth - 0.2) / 1.8 * 255, 0, 255).astype(np.uint8)
                    heat = cv2.applyColorMap(scale, cv2.COLORMAP_TURBO)
                    heat[depth <= 0] = 0
                    previews = [
                        (
                            f"{cam} RGB frame {i}",
                            Image.fromarray(cv2.cvtColor(color, cv2.COLOR_BGR2RGB)),
                        ),
                        (
                            f"{cam} depth 0.2-2.0 assumed m; black=invalid",
                            Image.fromarray(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)),
                        ),
                    ]
                    sheet(
                        previews,
                        folder / f"frame_{i:06d}_preview.jpg",
                        columns=2,
                        width=640,
                        height=400,
                    )
                    all_previews.extend(previews)
                    print(cam, stats, flush=True)
            except (ValueError, cv2.error) as exc:
                traceback.print_exc()
                report["cameras"].setdefault(cam, {})["error"] = str(exc)
                print(cam, "FAILED", str(exc), flush=True)
            finally:
                dump(args.output / "report.json", report)
    if all_previews:
        sheet(
            all_previews,
            args.output / "depth_overview.jpg",
            columns=2,
            width=640,
            height=400,
        )


if __name__ == "__main__":
    main()
