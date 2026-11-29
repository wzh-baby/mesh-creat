"""Prepare SAM2 masks from selected RGB and RGB-D observations."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from raw_views import choose_views

ROOT = Path(__file__).resolve().parents[1]


def largest_component(mask):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    if len(stats) == 1:
        return mask.astype(bool)
    return labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()


def save_view(folder, row, mask):
    key = f"cam{row['camera']}-f{row['frame']}"
    path = folder / (key + "-mask.png")
    if not cv2.imwrite(str(path), mask):
        raise OSError(path)
    return {**row, "id": key, "mask": str(path), "distortion": [0.0] * 5}


def reviewed_targets(path, spec, frames, images, model, report_dir=None):
    report_dir = report_dir or path.parent
    report_dir.mkdir(parents=True, exist_ok=True)
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    predictor = SAM2ImagePredictor(model)
    indexed = {
        (row["camera"], row["frame"]): (row, image)
        for row, image in zip(frames, images, strict=True)
    }
    calibrated = frames[0].get("world_to_camera") is not None
    if calibrated:
        from calibrated_targets import stereo_support_normal, support_normal

        last_rgb = {cam: max((r for r in frames if r["camera"] == cam),
                             key=lambda r: r["reference_frame"])["rgb"] for cam in {r["camera"] for r in frames}}
        reference_index = {
            (row["camera"], row["reference_frame"]): (row, image)
            for row, image in zip(frames, images, strict=True)
        }
        support_camera = spec.get("support_camera", frames[0]["camera"])
        try:
            support_row, support_image = next(
                (row, image)
                for row, image in zip(frames, images, strict=True)
                if row["camera"] == support_camera
            )
        except StopIteration as exc:
            raise ValueError(f"Missing support camera: {support_camera}") from exc
        try:
            up = support_normal(support_row, cv2.cvtColor(support_image, cv2.COLOR_RGB2BGR)).tolist()
        except ValueError:
            up = stereo_support_normal(path.parent / "inspect", support_row).tolist()
    manifest, panels = [], []
    def segment_target(target, name):
        folder = path.parent / name
        folder.mkdir(exist_ok=True)
        rows, texture_views = [], []
        used = set()
        for observation in target["observations"]:
            by_reference = calibrated and "reference_frame" in observation
            index_by = reference_index if by_reference else indexed
            key = (
                observation.get("camera", 0),
                observation["reference_frame" if by_reference else "frame"],
            )
            if key not in index_by:
                raise ValueError(
                    f"Missing reviewed observation for {name}: {key}"
                )
            row, image = index_by[key]
            identity = (row["camera"], row["frame"])
            if identity in used:
                raise ValueError(f"Duplicate reviewed observation for {name}: {key}")
            used.add(identity)
            points = np.asarray(
                observation.get("points", []), dtype=np.float32
            ).reshape(-1, 3)
            box = np.asarray(observation["box"], dtype=np.float32)
            x0, y0, x1, y1 = box
            height, width = image.shape[:2]
            if not (0 <= x0 < x1 < width and 0 <= y0 < y1 < height):
                raise ValueError(f"Reviewed box outside frame {key}")
            if len(points) and not np.isin(points[:, 2], (0, 1)).all():
                raise ValueError("Point label must be 0 or 1")
            if calibrated:
                margin = max(24, round(max(x1 - x0, y1 - y0) * 0.28))
                left, top = max(0, int(x0) - margin), max(0, int(y0) - margin)
                right = min(width, int(x1) + margin + 1)
                bottom = min(height, int(y1) + margin + 1)
            else:
                left, top, right, bottom = 0, 0, width, height
            offset = np.array([left, top], dtype=np.float32)
            predictor.set_image(image[top:bottom, left:right])
            masks, scores, _ = predictor.predict(
                point_coords=points[:, :2] - offset if len(points) else None,
                point_labels=points[:, 2].astype(int) if len(points) else None,
                box=box - np.tile(offset, 2),
                multimask_output=True,
            )
            mask = np.zeros((height, width), dtype=bool)
            mask[top:bottom, left:right] = largest_component(masks[np.argmax(scores)])
            if calibrated:
                if mask.sum() < 150:
                    raise ValueError(f"Insufficient silhouette for {name} in {key}")
                row = {**row, "selection_score": float(observation.get("score", 1.0)), "final_rgb": last_rgb[row["camera"]]}
            else:
                valid_depth = np.load(row["depth"]) > 0.05
                if (mask & valid_depth).sum() < 150:
                    raise ValueError(f"Insufficient measured depth for {name} in {key}")
            texture_only = calibrated and observation.get("texture_only", False)
            destination = texture_views if texture_only else rows
            destination.append(save_view(folder, row, mask.astype("uint8") * 255))
            if not texture_only and len(rows) == 1:
                panel = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                panel[mask] = np.round(
                    panel[mask] * 0.66 + np.array([30, 240, 70]) * 0.34
                ).astype("uint8")
                cv2.rectangle(
                    panel, (int(x0), int(y0)), (int(x1), int(y1)), (60, 220, 50), 2
                )
                cv2.putText(
                    panel,
                    f"{name} {target['label']} / frame {key[1]}",
                    (20, 38),
                    0,
                    0.9,
                    (255, 255, 255),
                    2,
                )
                panels.append(
                    cv2.resize(panel, (640, 360), interpolation=cv2.INTER_AREA)
                )
        if len(rows) < 2:
            raise ValueError(f"Two reviewed observations are required for {name}")
        if calibrated and (
            len({r["camera"] for r in rows}) < 2
            or len({r["reference_frame"] for r in rows}) != 1
        ):
            raise ValueError(
                f"Reviewed silhouettes require multiple cameras at one reference frame for {name}"
            )
        rows, checks = choose_views(rows)
        manifest.append(
            {
                "name": name,
                "label": target["label"],
                "role": target.get("role"),
                **({"up": up} if calibrated else {}),
                "views": rows,
                "verification_views": checks + [
                    {**view, "purpose": "texture_only"} for view in texture_views
                ],
            }
        )
    import re
    for index, target in enumerate(spec["targets"], 1):
        name = target.get("name", f"object-{index:02d}")
        if not re.fullmatch(r"object-[0-9]+", name):
            raise ValueError(f"Invalid object ID: {name}")
        try:
            segment_target(target, name)
        except Exception as exc:
            manifest.append(dict(name=name, label=target["label"], role=target.get("role"),
                                 error=str(exc), views=[], verification_views=[]))
    if not panels:
        panels.append(cv2.resize(cv2.cvtColor(images[0], cv2.COLOR_RGB2BGR), (640, 360)))
    if len(panels) % 2:
        panels.append(np.zeros_like(panels[0]))
    cv2.imwrite(
        str(report_dir / "targets.jpg"),
        np.vstack([np.hstack(panels[i : i + 2]) for i in range(0, len(panels), 2)]),
    )
    (report_dir / "targets.json").write_text(json.dumps(manifest, indent=2))


def main(path, prompts=None, name=None):
    import torch

    sys.path.insert(0, str(ROOT / "third_party/sam2"))
    from sam2.build_sam import build_sam2
    frames = json.loads(path.read_text())["frames"]
    if prompts:
        spec = json.loads(prompts.read_text())
    else:
        from target_observations import propose
        spec = propose(frames, path.parent / "target-selection")
    report_dir = path.parent
    if name is not None:
        import re
        if not re.fullmatch(r"object-[0-9]+", name):
            raise ValueError(f"Invalid object ID: {name}")
        item, = [item for item in spec["targets"] if item["name"] == name]
        spec = {**spec, "targets": [item]}
        report_dir = path.parent / name / "segmentation"
    images = [cv2.cvtColor(cv2.imread(row["rgb"]), cv2.COLOR_BGR2RGB) for row in frames]
    model = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml",
                       str(ROOT / "checkpoints/sam2.1_hiera_large.pt"))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        reviewed_targets(path, spec, frames, images, model, report_dir)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None,
         sys.argv[3] if len(sys.argv) > 3 else None)
