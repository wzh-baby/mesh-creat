"""Review per-object SAM2 seeds and export masks ready for joint video tracking."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from inspect_episode import sheet
from check_camera_frames import read_frame
from tracking_spec import (
    load_spec,
    object_directory,
    validate_seed,
    seed_mask,
    write_json,
    validate_episode_source,
)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    document, objects, legacy = load_spec(args.prompts)
    audit = json.loads((args.episode / "audit.json").read_text())
    validate_episode_source(document, audit)
    for obj in objects:
        for camera, seeds in obj["streams"].items():
            for seed in seeds:
                meta = audit["streams"][camera]
                validate_seed(seed, meta["dimensions"], meta["decoded_frames"])
    args.output.mkdir(parents=True, exist_ok=True)
    predictor = None
    previews, records, jobs = [], [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for obj in objects:
            candidates = []
            for camera, seeds in obj["streams"].items():
                for seed in seeds:
                    index = seed["frame_index"]
                    folder = (
                        object_directory(args.output, obj, legacy)
                        / f"{camera}_{index:06d}"
                    )
                    folder.mkdir(parents=True, exist_ok=True)
                    rgb = cv2.cvtColor(
                        read_frame(args.episode, camera, index, audit),
                        cv2.COLOR_BGR2RGB,
                    )
                    if not seed.get("mask_path"):
                        if predictor is None:
                            predictor = SAM2ImagePredictor(
                                build_sam2(
                                    "configs/sam2.1/sam2.1_hiera_l.yaml",
                                    "checkpoints/sam2.1_hiera_large.pt",
                                    device="cuda",
                                    apply_postprocessing=False,
                                )
                            )
                        predictor.set_image(rgb)
                    mask, scores = seed_mask(predictor, seed)
                    if not mask.any():
                        raise ValueError(
                            f'Empty seed: object {obj["object_id"]}, {camera}, {index}'
                        )
                    Image.fromarray(rgb).save(folder / "rgb.png")
                    Image.fromarray(mask.astype(np.uint8) * 255).save(
                        folder / "mask.png"
                    )
                    seed["mask_path"] = str((folder / "mask.png").resolve())
                    y, x = np.where(mask)
                    overlay = rgb.copy()
                    overlay[mask] = (
                        overlay[mask] * 0.65 + np.array([0, 255, 80]) * 0.35
                    ).astype(np.uint8)
                    crop = Image.fromarray(
                        overlay[
                            max(0, y.min() - 30) : y.max() + 31,
                            max(0, x.min() - 30) : x.max() + 31,
                        ]
                    )
                    previews.append(
                        (
                            f"object {obj['object_id']} {camera} f{index}",
                            crop.resize((crop.width * 2, crop.height * 2)),
                        )
                    )
                    records.append(
                        {
                            "object_id": obj["object_id"],
                            "name": obj.get("name"),
                            "stream": camera,
                            "frame": index,
                            "area": int(mask.sum()),
                            "part_scores": scores,
                        }
                    )
                    candidates.append(
                        {
                            "input": str(folder.resolve()),
                            "camera": camera,
                            "frame": index,
                            "mask_pixels": int(mask.sum()),
                        }
                    )
            if candidates:
                jobs.append(
                    {
                        "object_id": obj["object_id"],
                        "name": obj.get("name"),
                        "target_key": obj.get("target_key"),
                        "candidates": candidates,
                    }
                )
    sheet(previews, args.output / "overview.jpg", columns=3, width=500, height=480)
    write_json(args.output / "report.json", records)
    write_json(args.output / "tracking_prompts.json", document)
    write_json(args.output / "reconstruction_inputs.json", jobs)
    print(f"Reviewed {len(objects)} objects, {len(records)} camera/frame seeds")


if __name__ == "__main__":
    main()
