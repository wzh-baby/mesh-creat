#!/usr/bin/env python3
"""Agent-assisted mask audit and correction before SAM3D reconstruction.

The agent only proposes missing foreground prompt points. SAM2 produces the
actual correction mask, and conservative area/geometry checks decide whether
it may be merged into the original mask.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from codex_worker import sandbox_mode

ROOT = Path(__file__).resolve().parents[1]

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["views"],
    "properties": {
        "views": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "needs_correction", "parts", "reason"],
                "properties": {
                    "id": {"type": "string"},
                    "needs_correction": {"type": "boolean"},
                    "parts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["name", "points", "labels"],
                            "properties": {
                                "name": {"type": "string"},
                                "points": {
                                    "type": "array",
                                    "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                                },
                                "labels": {"type": "array", "items": {"type": "integer", "enum": [0, 1]}},
                            },
                        },
                    },
                    "reason": {"type": "string"},
                },
            },
        }
    },
}


def _overlay(rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    out = rgb.copy()
    out[mask] = (0.62 * out[mask] + 0.38 * np.array([0, 255, 70])).astype(np.uint8)
    return Image.fromarray(out)


def _run_agent(images: list[Path], prompt: str, out: Path) -> dict[str, Any]:
    schema = out / "mask_agent.schema.json"
    result = out / "mask_agent.result.json"
    invocation = out / "mask_agent.invocation.json"
    schema.write_text(json.dumps(SCHEMA, ensure_ascii=False, indent=2))
    command = [
        "codex", "exec", "--ephemeral", "--skip-git-repo-check",
        "--sandbox", sandbox_mode("read-only"), "--json", "--output-schema", str(schema),
        "-o", str(result),
    ]
    # argparse accepts one --image flag per image; keep this explicit for auditability.
    for image in images:
        command.extend(["--image", str(image)])
    command.append("-")
    invocation.write_text(json.dumps({"command": command, "images": [str(p) for p in images]}, indent=2))
    try:
        with (out / "mask_agent.events.jsonl").open("w") as events, (out / "mask_agent.stderr.log").open("w") as errors:
            proc = subprocess.run(command, input=prompt, text=True, stdout=events, stderr=errors, check=False, timeout=120)
    except subprocess.TimeoutExpired:
        proc = None
    if result.exists():
        return json.loads(result.read_text())
    # Some Codex CLI versions emit a valid agent_message before a sandboxed
    # auxiliary command fails. Recover that structured response instead of
    # silently skipping mask correction.
    for line in reversed((out / "mask_agent.events.jsonl").read_text().splitlines()):
        try:
            event = json.loads(line)
            item = event.get("item", {})
            if item.get("type") == "agent_message":
                return json.loads(item.get("text", ""))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    raise RuntimeError(f"mask agent failed with exit code {proc.returncode}")


def _valid_points(part: dict[str, Any], width: int, height: int) -> tuple[np.ndarray, np.ndarray] | None:
    points = np.asarray(part.get("points", []), dtype=np.float32)
    labels = np.asarray(part.get("labels", []), dtype=np.int32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0 or len(points) != len(labels):
        return None
    if not np.isfinite(points).all() or np.any(points[:, 0] < 0) or np.any(points[:, 0] >= width) or np.any(points[:, 1] < 0) or np.any(points[:, 1] >= height):
        return None
    return points, labels


def _conservative_union(original: np.ndarray, proposed: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, bool, str]:
    if not proposed.any():
        return original, False, "empty_sam2_correction"
    ys, xs = np.where(original)
    if not len(xs):
        return original, False, "empty_original_mask"
    # A correction must remain near the existing target; this prevents an agent
    # point on a hand/background from absorbing a large unrelated object.
    x0, x1 = xs.min(), xs.max(); y0, y1 = ys.min(), ys.max()
    pad = max(24, int(0.18 * max(x1 - x0, y1 - y0)))
    py, px = np.where(proposed)
    near = (px >= x0 - pad) & (px <= x1 + pad) & (py >= y0 - pad) & (py <= y1 + pad)
    proposed &= _box_mask(proposed.shape, (x0 - pad, y0 - pad, x1 + pad, y1 + pad))
    if not proposed.any() or not near.any():
        return original, False, "correction_far_from_target"
    added = int((proposed & ~original).sum())
    if added > max(0.35 * int(original.sum()), 100_000):
        return original, False, "correction_too_large"
    merged = original | proposed
    return merged, True, f"added_{added}_pixels"


def _box_mask(shape: tuple[int, int], box: tuple[int, int, int, int]) -> np.ndarray:
    h, w = shape
    x0, y0, x1, y1 = box
    out = np.zeros(shape, dtype=bool)
    out[max(0, y0):min(h, y1 + 1), max(0, x0):min(w, x1 + 1)] = True
    return out


def audit_and_correct(config_path: Path, output: Path) -> Path:
    """Run the vision agent, correct masks with SAM2, and return a config copy."""
    config_path = Path(config_path).resolve()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text())
    views = config.get("views", [])
    if not views:
        raise ValueError("mask agent requires explicit views")
    input_dir = output / "mask_agent_inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    agent_images: list[Path] = []
    prepared: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for view in views:
        rgb_path = (config_path.parent / view["rgb"]).resolve() if not Path(view["rgb"]).is_absolute() else Path(view["rgb"])
        mask_path = (config_path.parent / view["mask"]).resolve() if not Path(view["mask"]).is_absolute() else Path(view["mask"])
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        mask = np.asarray(Image.open(mask_path).convert("L")) > 127
        if rgb.shape[:2] != mask.shape or not mask.any():
            raise ValueError(f"invalid RGB/mask pair for {view['id']}")
        overlay = _overlay(rgb, mask)
        path = input_dir / f"{view['id']}_overlay.png"
        overlay.save(path)
        # The overlay contains the original RGB plus the mask boundary; sending
        # it once avoids redundant vision passes and keeps the audit focused.
        agent_images.append(path)
        prepared[view["id"]] = (rgb, mask)
        # The corrected config is written beside the agent artifacts, so all
        # image references must be absolute when it is reloaded.
        view["rgb"] = str(rgb_path)
        view["mask"] = str(mask_path)
    prompt = (
        "You are the mask quality auditor before SAM3D reconstruction. For each view, "
        "compare the attached RGB, binary mask, and overlay. Identify visible parts of "
        f"the target object '{config.get('object', 'object')}' that are outside the mask, "
        "especially thin handles, knobs, hinges, buttons, rims, and protrusions. "
        "Return only JSON matching the schema. For every missing part, provide 1-3 positive "
        "points on the missing foreground and negative points on nearby background/body. "
        "Set needs_correction=false and parts=[] when the mask is complete. Coordinates are "
        "absolute pixels in the corresponding image. Do not include hands, tools, or table."
    )
    report_path = output / "mask_agent_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else _run_agent(agent_images, prompt, output)
    # Persist the exact structured proposal used for correction.
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    # Import SAM2 lazily so non-agent recipes and plan mode remain dependency-free.
    import sys
    sys.path.insert(0, str(ROOT / "third_party/sam2"))
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    predictor = SAM2ImagePredictor(build_sam2(
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        str(ROOT / "checkpoints/sam2.1_hiera_large.pt"),
        device="cuda",
        apply_postprocessing=False,
    ))
    def normalise_id(value: str) -> str:
        return str(value).removesuffix("_overlay.png")
    by_id = {normalise_id(row.get("id")): row for row in report.get("views", [])}
    corrected = json.loads(json.dumps(config))
    # Prevent recursive auditing when the corrected recipe is handed back to
    # run_sam3d_multiview. The audit record remains next to the recipe.
    if isinstance(corrected.get("mask_agent"), dict):
        corrected["mask_agent"]["enabled"] = False
    decisions = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for view in corrected["views"]:
            rgb, original = prepared[view["id"]]
            row = by_id.get(view["id"], {"needs_correction": False, "parts": []})
            merged = original.copy()
            accepted = []
            predictor.set_image(rgb)
            for part in row.get("parts", []):
                valid = _valid_points(part, rgb.shape[1], rgb.shape[0])
                if valid is None:
                    continue
                points, labels = valid
                masks, scores, _ = predictor.predict(point_coords=points, point_labels=labels, multimask_output=False)
                proposal = masks[0].astype(bool)
                merged2, ok, reason = _conservative_union(merged, proposal, points)
                if ok:
                    merged = merged2
                    accepted.append({"name": part.get("name", "unknown"), "reason": reason, "score": float(scores[0])})
                else:
                    accepted.append({"name": part.get("name", "unknown"), "reason": reason, "score": float(scores[0])})
            if accepted:
                corrected_mask = output / "corrected_masks" / f"{view['id']}.png"
                corrected_mask.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray((merged * 255).astype(np.uint8)).save(corrected_mask)
                view["mask"] = str(corrected_mask)
            decisions.append({"view": view["id"], "agent_needs_correction": bool(row.get("needs_correction")), "accepted_parts": accepted, "original_pixels": int(original.sum()), "corrected_pixels": int(merged.sum())})
    (output / "mask_agent_decisions.json").write_text(json.dumps(decisions, ensure_ascii=False, indent=2))
    corrected_path = output / "mask_agent_config.json"
    corrected_path.write_text(json.dumps(corrected, ensure_ascii=False, indent=2))
    return corrected_path
