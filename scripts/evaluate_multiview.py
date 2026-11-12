"""Project one fixed mesh into synchronized cameras with explicit pose provenance."""

from tracking_spec import FIXED_CAMERAS

import argparse, json, csv
from pathlib import Path
import cv2, numpy as np
from PIL import Image
from mesh_validation import Rasterizer, camera, read_frame, mask_path, metrics, overlay
from inspect_episode import sheet

p = argparse.ArgumentParser(__doc__)
p.add_argument("config", type=Path)
a = p.parse_args()
config = json.loads(a.config.read_text())
base = Path(config["base"])
out = Path(config["output"])
out.mkdir(parents=True, exist_ok=True)
audit = json.loads((base / "audit.json").read_text())
cal = json.loads((base / "calibration.json").read_text())
cam_to_ref = json.loads(
    (base / "cross_camera_calibration/camera_to_RGBD0.json").read_text()
)
conventions = json.loads(
    (base / "cross_camera_calibration/transform_convention_check.json").read_text()
)
fixed_cameras = config.get("cameras", FIXED_CAMERAS)
if any(s not in FIXED_CAMERAS for s in fixed_cameras):
    raise ValueError("Projection requires fixed cameras")
streams = [s for s in fixed_cameras if s in audit["streams"]]
ts = {
    s: np.loadtxt(
        base / "timestamps" / f"{s}.csv",
        delimiter=",",
        skiprows=1,
        dtype=np.int64,
        ndmin=2,
    )[:, 1]
    for s in dict.fromkeys(["RGBD_0_color", *streams])
}
raster = Rasterizer(config["mesh"], config.get("mesh_scale", 1.0))
records = []
previews = []
for case in config["cases"]:
    ref = case["reference_frame"]
    time = ts["RGBD_0_color"][ref]
    if "pose" in case:
        Tobj = np.array(case["pose"])
    else:
        Tobj = np.array(
            json.loads(Path(case["pose_file"]).read_text())["object_to_RGBD0"]
        )
    for s in streams:
        index = int(np.argmin(abs(ts[s] - time)))
        delta = int(ts[s][index] - time)
        record = {
            "object": config["object"],
            "camera": s,
            "reference_frame": ref,
            "frame": index,
            "timestamp_ms": int(ts[s][index]),
            "delta_ms": delta,
            "role": case["role"],
            "pose_source": case["pose_source"],
            "mesh": config["mesh"],
        }
        if abs(delta) > 20:
            record["status"] = "no_frame_within_20ms"
            records.append(record)
            continue
        path = mask_path(base, s, index)
        if path is None:
            record["status"] = (
                "target_not_visible_in_reviewed_frames"
                if s in config.get("not_visible_cameras", [])
                else "mask_unavailable"
            )
            records.append(record)
            continue
        mask = np.asarray(Image.open(path)) > 127
        if not mask.any():
            record["status"] = "target_not_visible"
            records.append(record)
            continue
        if s not in cam_to_ref:
            record["status"] = "camera_pose_unavailable"
            records.append(record)
            continue
        K, D, _ = camera(cal, s)
        Tcam = np.linalg.inv(np.array(cam_to_ref[s])) @ Tobj
        z = raster.render(K, D, audit["streams"][s]["dimensions"], Tcam)
        depth = None
        depth_source = None
        if s.startswith("RGBD"):
            cam = s[:-6]
            for root in config["depth_roots"]:
                source = base / root / cam / f"frame_{index:06}.npz"
                if source.exists():
                    depth = np.load(source)["color_depth"]
                    depth_source = str(source.resolve())
                    break
        record.update(metrics(mask, z, depth))
        record.update(
            status="evaluated",
            depth_source=depth_source,
            camera_transform_interpretation=conventions.get(s, {}).get(
                "selected_convention", "reference_camera"
            ),
            all_match_epipolar_median_check_passed=conventions.get(s, {}).get(
                "image_consistent", True
            ),
        )
        rgb = cv2.cvtColor(read_frame(base, s, index, audit), cv2.COLOR_BGR2RGB)
        label = f"{s} f{index} {case['role']} IoU={record['silhouette_iou']:.3f}"
        if depth is not None and record.get("depth_median_abs_mm") is not None:
            label += f" depth med={record['depth_median_abs_mm']:.1f}mm"
        image = out / f"{s}_{index:06}.jpg"
        overlay(rgb, mask, z, label, image)
        record["overlay"] = str(image.resolve())
        np.savez_compressed(
            out / f"{s}_{index:06}_projection.npz",
            rendered_depth=z,
            observed_mask=mask,
            object_to_camera=Tcam,
        )
        previews.append((label, Image.open(image)))
        records.append(record)
        print(record, flush=True)
report = {
    "object": config["object"],
    "mesh": config["mesh"],
    "records": records,
    "metrics_definition": {
        "silhouette_iou": "intersection/union of rasterized mesh silhouette and SAM2 visible-object mask, including holes",
        "depth": "Axial camera-Z residual on intersection of SAM2 mask, projected mesh, and finite positive original stereo depth. No filling/correction. Coverage reported separately.",
        "heldout": "The object pose and mesh are held fixed from a separate resting frame; the validation mask/depth does not refine that pose.",
        "occlusion": "Visible masks exclude hands; full mesh projection can include hand-occluded surface, so occluded-frame IoU is diagnostic, not a pure geometry accuracy measure.",
    },
}
(out / "report.json").write_text(json.dumps(report, indent=2))
keys = [
    "object",
    "camera",
    "reference_frame",
    "frame",
    "role",
    "status",
    "silhouette_iou",
    "silhouette_precision",
    "silhouette_recall",
    "boundary_mean_px",
    "boundary_p95_px",
    "valid_depth_fraction_in_mask",
    "comparison_depth_pixels",
    "depth_median_abs_mm",
    "depth_p90_abs_mm",
    "depth_median_signed_mm",
]
with (out / "metrics.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
    w.writeheader()
    w.writerows(records)
if previews:
    sheet(previews, out / "projection_overview.jpg", columns=3, width=640, height=555)
