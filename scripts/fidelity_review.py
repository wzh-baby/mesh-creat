"""Gate a recording asset on geometric and photographic evidence before packaging."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from observe_articulation import STRING, array, infer, obj
from tracking_spec import write_json

ROOT = Path(__file__).resolve().parents[1]

VERDICT = {"type": "string", "enum": ["pass", "needs_review"]}


class NeedsReview(ValueError):
    """The available evidence does not support releasing this candidate."""


def finish(output, report, review=None, *, blocked=False):
    if review is not None:
        report["agent"] = review
    blocked = blocked or (review is not None and review["verdict"] != "pass")
    report["status"] = "needs_review" if blocked else "passed"
    write_json(output, report)
    if blocked:
        raise NeedsReview(f"Reconstruction needs visual review; see {output}")


def evidence_check(fit):
    registered = fit.get("geometry_verification")
    if registered is not None:
        held = [r["silhouette_iou"] for r in registered if r["role"] == "check"]
    else:
        held = [
            r["outer_silhouette_iou"]
            for r in fit.get("held_out_views", [])
            if r.get("mask_color_agreement") is None or r["mask_color_agreement"] >= 0.5
        ]
    coverage = fit.get("appearance", {}).get("photo_area_fraction", 0)
    return [
        {
            "name": "independent_silhouette",
            "iou": held,
            "minimum_iou": 0.78,
            "minimum_frames": 1,
            "passed": bool(held) and min(held) >= 0.78,
        },
        {
            "name": "registered_photo_coverage",
            "fraction": coverage,
            "minimum": 0.30,
            "passed": coverage >= 0.30,
        },
    ]


def contact_sheet(folder, frames, registered, directory):
    target = next(
        t
        for t in json.loads((folder.parent / "targets.json").read_text())
        if t["name"] == folder.name
    )
    rows = {(r["camera"], r["frame"]): r for r in frames}
    if registered:
        select = [r for r in registered if r["role"] in {"anchor", "check"}][:4]
        plan = json.loads((folder / "metric/fit.json").read_text())
        masks = {
            (r["camera"], r["frame"]): r["mask"]
            for r in plan["reference"]["observations"]
        }
    else:
        select = target["views"][:2] + target.get("verification_views", [])[:2]
        masks = {(r["camera"], r["frame"]): r["mask"] for r in select}
    panels = []
    for item in select:
        key = (item["camera"], item["frame"])
        im = cv2.imread(rows[key]["rgb"])
        mask = cv2.imread(str(ROOT / masks[key]), 0)
        x, y, w, h = cv2.boundingRect(mask)
        margin = max(12, round(0.14 * max(w, h)))
        crop = im[
            max(0, y - margin) : y + h + margin, max(0, x - margin) : x + w + margin
        ]
        factor = min(276 / crop.shape[1], 245 / crop.shape[0])
        crop = cv2.resize(
            crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA
        )
        tile = np.full((285, 300, 3), 237, "uint8")
        top, left = (249 - crop.shape[0]) // 2, (300 - crop.shape[1]) // 2
        tile[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
        cv2.putText(
            tile,
            f"{key[0]} / frame {key[1]}",
            (8, 271),
            0,
            0.49,
            (56, 56, 56),
            1,
            cv2.LINE_AA,
        )
        panels.append(tile)
    if not panels:
        raise ValueError("No recording crops for fidelity review")
    output = directory / "recording-crops.jpg"
    if not cv2.imwrite(str(output), np.hstack(panels)):
        raise OSError(output)
    return output


def run(folder, mode, *, repair=None):
    fit = json.loads((folder / "metric/fit.json").read_text())
    checks = evidence_check(fit)
    report = {"mode": mode, "status": "failed", "checks": checks}
    if repair:
        report["replacement_observation"] = repair
    output = folder / "asset/fidelity.json"
    # RGB-D recordings without calibrated holdouts still receive visual review.
    # A measured failure on independent views cannot be cleared by the Agent.
    blocked = (
        not all(item["passed"] for item in checks)
        if mode == "evidence" or fit.get("geometry_verification") is not None
        else bool(checks[0]["iou"]) and not checks[0]["passed"]
    )
    review = None
    if mode == "agent":
        directory = folder / "fidelity-observer"
        directory.mkdir(exist_ok=True)
        frames = json.loads((folder.parent / "recording.json").read_text())["frames"]
        photo = contact_sheet(
            folder, frames, fit.get("geometry_verification"), directory
        )
        try:
            review = infer(
                directory,
                "visual_fidelity",
                [photo, folder / "asset/orthographic.jpg"],
                "Use only the attached images. Do not use tools or access the filesystem. The first image is cropped RGB evidence from the same recorded asset. The second "
                "shows the exported textured mesh orthographically. Assess whether visible proportions, "
                "outline, color blocks and printing are consistent with the evidence. Account for "
                "projection and finger occlusion. Return needs_review only for a clear, material "
                "mismatch demonstrated by a referenced frame, such as flattened geometry, wrong silhouette, "
                "background contamination or visibly stretched decals. Report any invisible regions and "
                "texture limitations as observations. Diagnoses cannot supply dimensions or generate textures.",
                obj(
                    {
                        "verdict": VERDICT,
                        "issues": array(STRING),
                    }
                ),
            )
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            write_json(output, {**report, "agent_error": str(exc)})
            raise
    finish(output, report, review, blocked=blocked)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
