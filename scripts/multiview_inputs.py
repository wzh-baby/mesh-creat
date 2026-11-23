"""Validate and crop synchronized multiview image/mask conditions."""

import json
import math

import cv2
import numpy as np
from PIL import Image
from sam3d_common import digest, resolve


def _select_reconstruction_rows(config, config_path):
    """Select the first valid frame per camera without scanning an episode.

    ``view_candidates`` is ordered. The first candidate must be frame zero and
    later candidates are explicit, sparse fallbacks. Only candidates up to the
    first valid mask are opened. Later RGB-only structural views remain outside
    this list and are never passed to SAM3D.
    """
    if "view_candidates" not in config:
        return config["views"], {}
    groups = config["view_candidates"]
    if len(groups) < 2 or len({row.get("id") for row in groups}) != len(groups):
        raise ValueError("view_candidates needs at least two unique camera ids")
    minimum = int(config.get("frame_policy", {}).get("min_mask_pixels", 16))
    if minimum < 1:
        raise ValueError("frame_policy.min_mask_pixels must be positive")
    selected, decisions = [], {}
    for group in groups:
        candidates = group.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"No candidates for camera {group.get('id')}")
        first_frame = candidates[0].get("frame")
        if first_frame != 0:
            raise ValueError(
                f"{group.get('id')}: first reconstruction candidate must be frame 0"
            )
        choice = None
        for rank, candidate in enumerate(candidates):
            if type(candidate.get("frame")) is not int or candidate["frame"] < 0:
                raise ValueError(f"Invalid frame candidate for {group.get('id')}")
            if not candidate.get("rgb") or not candidate.get("mask"):
                raise ValueError(
                    f"{group.get('id')}: every reconstruction candidate needs rgb and mask"
                )
            rgb_path = resolve(config_path.parent, candidate["rgb"])
            mask_path = resolve(config_path.parent, candidate["mask"])
            if not rgb_path.is_file() or not mask_path.is_file():
                continue
            try:
                rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
                mask = np.asarray(Image.open(mask_path).convert("L")) > 127
            except (OSError, ValueError):
                continue
            if rgb.shape[:2] != mask.shape or int(mask.sum()) < minimum:
                continue
            choice = {
                **group,
                **candidate,
                "rgb": str(rgb_path),
                "mask": str(mask_path),
                "candidate_rank": rank,
                "fallback_used": rank > 0,
            }
            break
        if choice is None:
            raise ValueError(
                f"{group.get('id')}: frame 0 and all explicit fallbacks have no usable mask"
            )
        selected.append(choice)
        decisions[group["id"]] = {
            "selected_frame": choice["frame"],
            "candidate_rank": choice["candidate_rank"],
            "fallback_used": choice["fallback_used"],
            "candidate_count": len(candidates),
        }
    return selected, decisions


def _structure_view_metadata(config, config_path):
    """Resolve later RGB views for structure analysis without loading them."""
    rows = config.get("structure_views", [])
    if not isinstance(rows, list):
        raise ValueError("structure_views must be a list")
    result = []
    for row in rows:
        if not row.get("id") or not row.get("rgb"):
            raise ValueError("Each structure view needs id and rgb")
        item = {**row, "rgb": str(resolve(config_path.parent, row["rgb"]))}
        if row.get("mask"):
            item["mask"] = str(resolve(config_path.parent, row["mask"]))
        result.append(item)
    return result


def load_views(config_path):
    config_path = config_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "views" not in config and "view_candidates" not in config:
        raise ValueError(
            "Multiview config requires views or view_candidates with RGB images and masks. "
            "Use configs/multiview.example.json as a template."
        )
    rows, frame_decisions = _select_reconstruction_rows(config, config_path)
    if len(rows) < 2 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("At least two uniquely named views are required")
    if not config.get("same_object_state"):
        raise ValueError(
            "Confirm same_object_state for synchronized/static observations"
        )
    timestamps = [r["timestamp_ms"] for r in rows if "timestamp_ms" in r]
    if timestamps and len(timestamps) != len(rows):
        raise ValueError("Timestamps must be provided for every view or none")
    if timestamps and max(timestamps) - min(timestamps) > config.get(
        "max_time_delta_ms", 20
    ):
        raise ValueError("Views exceed synchronization tolerance")
    views = []
    for row in rows:
        if row.get("calibration_valid") is False:
            raise ValueError(f"Rejected calibration for {row['id']}")
        rgb_path = resolve(config_path.parent, row["rgb"])
        mask_path = resolve(config_path.parent, row["mask"])
        rgb = np.asarray(Image.open(rgb_path).convert("RGB")).copy()
        mask = np.asarray(Image.open(mask_path).convert("L")) > 127
        if rgb.shape[:2] != mask.shape or not mask.any():
            raise ValueError(f"Empty or incompatible mask: {row['id']}")
        reliability = float(row.get("reliability", 1.0))
        if not math.isfinite(reliability) or not 0 <= reliability <= 1:
            raise ValueError("Reliability must be finite and in [0, 1]")
        hashes = {"rgb": digest(rgb_path), "mask": digest(mask_path)}
        if row.get("unknown_mask"):
            unknown_path = resolve(config_path.parent, row["unknown_mask"])
            unknown = np.asarray(Image.open(unknown_path).convert("L")) > 127
            if unknown.shape != mask.shape:
                raise ValueError("Unknown mask size differs")
            # Exclude uncertain RGB evidence. This does not supply an amodal mask
            # or mark unknown 3D space empty. Global downweighting is conservative.
            overlap = float((unknown & mask).sum() / mask.sum())
            reliability *= 1 - overlap
            rgb[unknown] = 127
            mask = mask & ~unknown
            hashes["unknown_mask"] = digest(unknown_path)
        if not mask.any():
            raise ValueError(f"No observed object pixels: {row['id']}")
        ys, xs = np.where(mask)
        pad = max(8, round(max(np.ptp(xs), np.ptp(ys)) * 0.12))
        x0, x1 = (
            max(0, int(xs.min()) - pad),
            min(mask.shape[1], int(xs.max()) + pad + 1),
        )
        y0, y1 = (
            max(0, int(ys.min()) - pad),
            min(mask.shape[0], int(ys.max()) + pad + 1),
        )
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        sharpness = float(
            np.var(cv2.Laplacian(gray, cv2.CV_32F)[inner if inner.any() else mask])
        )
        # Only a view-quality heuristic, not a completeness/visibility estimate.
        quality = math.sqrt(float(mask.sum())) * math.log1p(sharpness) * reliability
        clipped = bool(
            mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
        )
        if clipped:
            quality *= 0.5
        rgba = np.dstack((rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1].astype(np.uint8) * 255))
        views.append(
            {
                "id": row["id"],
                "rgba": rgba,
                "quality": quality,
                "reliability": reliability,
                "mask_pixels": int(mask.sum()),
                "sharpness": sharpness,
                "touches_image_border": clipped,
                "crop_xyxy": [x0, y0, x1, y1],
                "input_sha256": hashes,
                "rgb": str(rgb_path),
                "mask": str(mask_path),
                "timestamp_ms": row.get("timestamp_ms"),
            }
        )
    anchor_id = config.get("anchor", "auto")
    if anchor_id == "auto":
        anchor = max(views, key=lambda v: v["quality"])
    else:
        anchor = next((v for v in views if v["id"] == anchor_id), None)
        if anchor is None:
            raise ValueError("Unknown anchor")
    if anchor["quality"] <= 0:
        raise ValueError("Anchor has no reliable observations")
    views = [anchor] + [v for v in views if v is not anchor]
    for v in views:
        v["weight"] = min(1.0, v["quality"] / anchor["quality"])
    if sum(v["weight"] > 0 for v in views) < 2:
        raise ValueError("Multi-view run needs two usable observations")
    config["structure_views"] = _structure_view_metadata(config, config_path)
    config["frame_decisions"] = frame_decisions
    config["reconstruction_frame_policy"] = (
        config.get("frame_policy", {}).get("mode", "explicit_views")
    )
    return config, views
