"""Read-only HDF5 audit, video extraction, frame previews and timestamp matching."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw


def plain(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return [plain(x) for x in value.tolist()]
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(x) for x in value]
    return value


def read_json_dataset(dataset):
    # Recorders use both scalar strings and one-element string arrays.
    return json.loads(np.asarray(dataset[()]).item())


def dump(path, value):
    path.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2) + "\n")


def sheet(items, path, columns=2, width=640, height=440):
    canvas = Image.new(
        "RGB",
        (columns * width, ((len(items) + columns - 1) // columns) * height),
        "#18202b",
    )
    draw = ImageDraw.Draw(canvas)
    for i, (label, frame) in enumerate(items):
        x, y = i % columns * width, i // columns * height
        frame = frame.copy()
        frame.thumbnail((width, height - 35))
        canvas.paste(frame, (x + (width - frame.width) // 2, y + 35))
        draw.text((x + 12, y + 10), label, fill="white")
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    for sub in ["videos", "first_frames", "previews", "timestamps"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    report = {
        "source": str(args.source.resolve()),
        "sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "streams": {},
        "schema": {},
        "attributes": {},
        "warnings": [],
    }
    first_frames, timelines, timestamp_arrays = [], [], {}
    with h5py.File(args.source, "r") as f:

        def record(name, obj):
            if obj.attrs:
                report["attributes"][name] = plain(dict(obj.attrs))
            if isinstance(obj, h5py.Dataset):
                report["schema"][name] = {
                    "shape": list(obj.shape),
                    "dtype": str(obj.dtype),
                }

        f.visititems(record)
        unit = plain(f.attrs.get("timestamp_unit", "ms"))
        if unit != "ms":
            raise ValueError(f"Unsupported HDF5 timestamp unit: {unit!r}")
        tolerance = float(f.attrs.get("tolerance_ms", 20))
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError(f"Invalid timestamp tolerance: {tolerance}")
        report["timestamp_unit_interpretation"] = (
            "milliseconds declared by recorder" if "timestamp_unit" in f.attrs
            else "milliseconds inferred from legacy recording timestamps"
        )
        root = f["dataset/observation/image"]
        if "calibration/json" in f:
            rig = read_json_dataset(f["calibration/json"])
            if rig.get("reference_camera") != "RGBD_0" or rig.get("translation_unit") != "m":
                raise ValueError("Expected metric rig calibration relative to RGBD_0")
            report["rig_calibration"] = {
                key: rig[key] for key in ("reference_camera", "translation_unit", "preliminary", "status")
                if key in rig
            }
            report["rig_color_streams"] = [
                f"{name}_color"
                for name in sorted(root)
                if "color/extrinsics" in root[name]
                and rig.get(name, {}).get("color", {}).get("relative_to_who") == "RGBD_0"
            ]
        calibration = {}
        for camera in root:
            group = root[camera]
            calibration[camera] = {}
            if "inner_extrinsic" in group:
                calibration[camera]["inner_extrinsic"] = read_json_dataset(
                    group["inner_extrinsic"]
                )
            channels = (
                ["color", "left", "right"] if camera.startswith("RGBD") else ["rgb"]
            )
            for channel in channels:
                stream = group if channel == "rgb" else group[channel]
                key = camera if channel == "rgb" else camera + "_" + channel
                timestamp_key = (
                    channel + "_timestamp"
                    if channel in ("left", "right")
                    else "timestamp"
                )
                ts = group[timestamp_key][:]
                timestamp_arrays[key] = ts
                np.savetxt(
                    out / "timestamps" / f"{key}.csv",
                    np.column_stack([np.arange(len(ts)), ts]),
                    delimiter=",",
                    header="frame_index,timestamp_raw",
                    comments="",
                    fmt=("%d", "%.17g"),
                )
                calibration[camera][channel] = {}
                for field in ["intrinsics", "extrinsics"]:
                    if field in stream:
                        calibration[camera][channel][field] = {
                            "value": plain(stream[field][:]),
                            "attrs": plain(dict(stream[field].attrs)),
                        }
                blob = stream["data"][:].tobytes()
                suffix = ".mkv" if blob.startswith(b"\x1aE\xdf\xa3") else ".hevc"
                video = out / "videos" / (key + suffix)
                video.write_bytes(blob)
                cap = cv2.VideoCapture(str(video))
                fps = cap.get(cv2.CAP_PROP_FPS)
                selected = set(np.linspace(0, len(ts) - 1, 6).astype(int).tolist())
                samples, n, dimensions = [], 0, None
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    dimensions = [frame.shape[1], frame.shape[0]]
                    if n == 0 or n in selected:
                        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        if n == 0:
                            rgb.save(out / "first_frames" / (key + ".png"))
                            if channel in ("rgb", "color"):
                                first_frames.append(
                                    (
                                        f"{key} | frame 0 | {dimensions[0]}x{dimensions[1]}",
                                        rgb.copy(),
                                    )
                                )
                        if n in selected:
                            samples.append(
                                (
                                    f"{key} | frame {n} | t={(float(ts[n])-float(ts[0]))/1000:.3f}s",
                                    rgb.copy(),
                                )
                            )
                    n += 1
                cap.release()
                if not n:
                    raise RuntimeError(f"Cannot decode {video}")
                sheet(
                    samples,
                    out / "previews" / (key + "_timeline.jpg"),
                    columns=3,
                    width=480,
                    height=330,
                )
                if channel in ("rgb", "color"):
                    timelines.extend(samples)
                dt = np.diff(ts)
                stats = {
                    "count": len(ts),
                    "first": ts[0].item(),
                    "last": ts[-1].item(),
                    "duration_raw": (ts[-1] - ts[0]).item(),
                    "median_step_raw": float(np.median(dt)) if dt.size else None,
                    "max_step_raw": dt.max().item() if dt.size else None,
                    "non_increasing_count": int(np.sum(dt <= 0)),
                }
                report["streams"][key] = {
                    "video": str(video.resolve()),
                    "decoded_frames": n,
                    "dimensions": dimensions,
                    "container_fps": fps,
                    "timestamps": stats,
                    "frame_timestamp_count_match": n == len(ts),
                }
                if n != len(ts):
                    report["warnings"].append(
                        f"{key}: decoded frame count {n} != timestamp count {len(ts)}"
                    )
                print(key, json.dumps(report["streams"][key]), flush=True)
        dump(out / "calibration.json", calibration)
        aligned = f["dataset/observation/aligned_timestamp"][:]
        report["aligned_timestamp_count"] = len(aligned)
        report["aligned_equals_RGBD_0"] = bool(
            np.array_equal(aligned, timestamp_arrays["RGBD_0_color"])
        )
    ref = timestamp_arrays["RGBD_0_color"]
    report["synchronization"] = {
        "reference": "RGBD_0_color",
        "tolerance_ms": tolerance,
        "provisional_tolerance_ms": tolerance,
        "streams": {},
    }
    with (out / "timestamp_matches.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "reference_frame",
                "reference_timestamp",
                "stream",
                "frame",
                "timestamp",
                "delta_ms",
                f"within_{tolerance:g}ms",
            ]
        )
        for key, ts in timestamp_arrays.items():
            if np.any(np.diff(ts) <= 0):
                report["warnings"].append(
                    f"{key}: nonmonotonic timestamps, matching skipped"
                )
                continue
            pos = np.searchsorted(ts, ref)
            lo, hi = np.clip(pos - 1, 0, len(ts) - 1), np.clip(pos, 0, len(ts) - 1)
            idx = np.where(abs(ts[lo] - ref) <= abs(ts[hi] - ref), lo, hi)
            delta = ts[idx] - ref
            report["synchronization"]["streams"][key] = {
                "median_abs_ms": float(np.median(abs(delta))),
                "p95_abs_ms": float(np.percentile(abs(delta), 95)),
                "max_abs_ms": abs(delta).max().item(),
                f"outside_{tolerance:g}ms": int(np.sum(abs(delta) > tolerance)),
                "reused_frame_matches": int(len(idx) - len(np.unique(idx))),
            }
            for i, (j, d) in enumerate(zip(idx, delta)):
                writer.writerow(
                    [
                        i,
                        ref[i].item(),
                        key,
                        int(j),
                        ts[j].item(),
                        d.item(),
                        bool(abs(d) <= tolerance),
                    ]
                )
    for name, channels in calibration.items():
        inner = channels.get("inner_extrinsic", {})
        if "left" in channels and not ({"left_to_right", "right_to_left"} & inner.keys()):
            report["warnings"].append(f"{name}: no left/right stereo transform recorded")
        if "rgb" in channels and "extrinsics" not in channels["rgb"]:
            report["warnings"].append(f"{name}: no extrinsics recorded")
    if not any("depth" in path.split("/") for path in report["schema"]):
        report["warnings"].append("No independent depth dataset found in this file.")
    dump(out / "audit.json", report)
    sheet(first_frames, out / "first_frames_overview.jpg", columns=2)
    sheet(timelines, out / "timeline_overview.jpg", columns=6, width=320, height=235)
    print("Saved", out.resolve())


if __name__ == "__main__":
    main()
