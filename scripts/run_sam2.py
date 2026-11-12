"""Track all HDF5-selected objects together in each fixed camera.

Accepts legacy {object_id, streams} or semantic {source, objects} prompts.
Semantic outputs use objects/object_NNN/<camera>/masks; legacy paths are preserved.
"""

import argparse
import csv
import gc
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from sam2.build_sam import build_sam2_video_predictor
from inspect_episode import sheet
from tracking_spec import (
    load_spec,
    object_directory,
    validate_seed,
    write_json,
    seed_mask,
    validate_episode_source,
)


def prepare_frames(episode, camera, meta, count, destination, start=0):
    cached = episode / "frames" / camera
    capture = None
    decoded = 0
    try:
        for local_index in range(count):
            index = start + local_index
            source = cached / f"{index:06d}.jpg"
            target = destination / f"{local_index:06d}.jpg"
            if source.exists():
                target.symlink_to(source.resolve())
            else:
                if capture is None:
                    capture = cv2.VideoCapture(meta["video"])
                while decoded <= index:
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(f"Cannot decode {camera} frame {decoded}")
                    decoded += 1
                if not cv2.imwrite(str(target), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise RuntimeError(f"Cannot decode {camera} frame {index}")
    finally:
        if capture is not None:
            capture.release()


def propagate(predictor, state, objects, camera):
    first_frames = [
        min(seed["frame_index"] for seed in obj["streams"][camera]) for obj in objects
    ]
    for reverse, start in [(False, min(first_frames)), (True, max(first_frames))]:
        if reverse and start == 0:
            continue
        for index, ids, logits in predictor.propagate_in_video(
            state, start_frame_idx=start, reverse=reverse
        ):
            for obj in objects:
                object_id = obj["object_id"]
                yield index, object_id, (
                    logits[list(ids).index(object_id), 0] > 0
                ).cpu().numpy()


def _run(
    episode, prompts_path, output, checkpoint, config, count=None, source=None, start=0
):
    episode, output = Path(episode), Path(output)
    document, objects, legacy = load_spec(prompts_path, source)
    audit = json.loads((episode / "audit.json").read_text())
    if start < 0 or (count is not None and count < 1):
        raise ValueError("Start must be nonnegative and frame count must be positive")
    validate_episode_source(document, audit)
    cameras = sorted({camera for obj in objects for camera in obj["streams"]})
    for camera in cameras:
        meta = audit["streams"][camera]
        if not meta["frame_timestamp_count_match"]:
            raise ValueError(f"{camera}: frame/timestamp count mismatch")
        stop = (
            min(start + count, meta["decoded_frames"])
            if count
            else meta["decoded_frames"]
        )
        if start >= stop:
            raise ValueError(f"{camera}: start is past the end of the stream")
        for obj in objects:
            for seed in obj["streams"].get(camera, []):
                validate_seed(seed, meta["dimensions"], stop)
                if seed["frame_index"] < start:
                    raise ValueError(f"{camera}: seed precedes the tracking window")
    signature = {
        "objects": objects,
        "episode_sha256": audit["sha256"],
        "count": count,
        "checkpoint": str(Path(checkpoint).resolve()),
        "config": config,
    }
    if start:
        signature["start"] = start
    signature["seed_hashes"] = {
        seed["mask_path"]: hashlib.sha256(
            Path(seed["mask_path"]).read_bytes()
        ).hexdigest()
        for obj in objects
        for seeds in obj["streams"].values()
        for seed in seeds
        if seed.get("mask_path")
    }
    output.mkdir(parents=True, exist_ok=True)
    signature_path = output / "tracking_signature.json"
    if signature_path.exists() and json.loads(signature_path.read_text()) != signature:
        raise ValueError(
            "Output belongs to a different run. Choose another output directory."
        )
    if not signature_path.exists() and any(output.iterdir()):
        raise ValueError(
            "Existing output has no tracking signature. Choose an empty output directory."
        )
    write_json(signature_path, signature)
    write_json(output / "prompts_used.json", document)
    summary = {
        "status": "running",
        "objects": {},
        "scope": "window" if start else ("prefix" if count else "full_video"),
        "start_frame": start,
        "checkpoint": str(Path(checkpoint).resolve()),
        "config": config,
        "postprocessing": False,
    }
    if legacy:
        summary.update(object_id=objects[0]["object_id"], streams={})
    write_json(output / "run_summary.json", summary)
    predictor = build_sam2_video_predictor(
        config, str(checkpoint), device="cuda", apply_postprocessing=False
    )
    image_predictor = None
    for camera in cameras:
        active = [
            {
                **obj,
                "streams": {
                    camera: [
                        {**seed, "frame_index": seed["frame_index"] - start}
                        for seed in obj["streams"][camera]
                    ]
                },
            }
            for obj in objects
            if camera in obj["streams"]
        ]
        meta = audit["streams"][camera]
        remaining = meta["decoded_frames"] - start
        frame_count = min(count or remaining, remaining)
        records = {obj["object_id"]: {} for obj in active}
        previews = {obj["object_id"]: {} for obj in active}
        samples = set(np.linspace(0, frame_count - 1, min(8, frame_count)).astype(int))
        with tempfile.TemporaryDirectory(prefix="sam2_frames_") as temporary:
            frames = Path(temporary)
            prepare_frames(episode, camera, meta, frame_count, frames, start)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                state = predictor.init_state(
                    video_path=str(frames),
                    offload_video_to_cpu=True,
                    offload_state_to_cpu=True,
                )
                for obj in active:
                    folder = object_directory(output, obj, legacy) / camera
                    (folder / "masks").mkdir(parents=True, exist_ok=True)
                    for seed in sorted(
                        obj["streams"][camera], key=lambda item: item["frame_index"]
                    ):
                        if seed.get("mask_path") or seed.get("parts"):
                            if seed.get("parts") and not seed.get("mask_path"):
                                from sam2.sam2_image_predictor import SAM2ImagePredictor

                                if image_predictor is None:
                                    image_predictor = SAM2ImagePredictor(predictor)
                                image_predictor.set_image(
                                    np.array(
                                        Image.open(
                                            frames / f"{seed['frame_index']:06d}.jpg"
                                        )
                                    )
                                )
                            mask, _ = seed_mask(image_predictor, seed)
                            predictor.add_new_mask(
                                state, seed["frame_index"], obj["object_id"], mask
                            )
                        else:
                            predictor.add_new_points_or_box(
                                state,
                                seed["frame_index"],
                                obj["object_id"],
                                points=np.asarray(seed["points"], dtype=np.float32),
                                labels=np.asarray(seed["labels"], dtype=np.int32),
                            )
                folders = {
                    obj["object_id"]: object_directory(output, obj, legacy) / camera
                    for obj in active
                }
                for index, object_id, mask in propagate(
                    predictor, state, active, camera
                ):
                    frame_index = start + index
                    path = folders[object_id] / "masks" / f"{frame_index:06d}.png"
                    temporary_mask = path.with_suffix(".tmp.png")
                    Image.fromarray(mask.astype(np.uint8) * 255).save(temporary_mask)
                    os.replace(temporary_mask, path)
                    area = int(mask.sum())
                    touches = bool(
                        mask[0].any()
                        or mask[-1].any()
                        or mask[:, 0].any()
                        or mask[:, -1].any()
                    )
                    records[object_id][frame_index] = [
                        frame_index,
                        area,
                        area == 0,
                        touches,
                    ]
                    if index in samples:
                        rgb = np.array(Image.open(frames / f"{index:06d}.jpg"))
                        rgb[mask] = (
                            rgb[mask] * 0.55 + np.array([0, 255, 100]) * 0.45
                        ).astype(np.uint8)
                        previews[object_id][index] = (
                            f"{camera} object {object_id} frame {frame_index}",
                            Image.fromarray(rgb),
                        )
                del state
        for obj in active:
            object_id = obj["object_id"]
            rows = records[object_id]
            if set(rows) != set(range(start, start + frame_count)):
                raise RuntimeError(
                    f"{camera} object {object_id}: incomplete propagation"
                )
            folder = folders[object_id]
            with (folder / "mask_metrics.csv").open("w") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    ["frame_index", "area_pixels", "empty", "touches_image_boundary"]
                )
                writer.writerows(rows[index] for index in sorted(rows))
            sheet(
                [previews[object_id][index] for index in sorted(previews[object_id])],
                folder / "qa_overview.jpg",
                columns=3,
            )
            stats = {
                "mask_count": len(rows),
                "empty_frames": [index for index, row in rows.items() if row[2]],
                "initialization_frames": [
                    start + seed["frame_index"] for seed in obj["streams"][camera]
                ],
            }
            item = summary["objects"].setdefault(
                str(object_id), {"name": obj.get("name"), "streams": {}}
            )
            item["streams"][camera] = stats
            if legacy:
                summary["streams"][camera] = stats
        write_json(output / "run_summary.json", summary)
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"Completed {camera}: {len(active)} objects, {frame_count} frames",
            flush=True,
        )
    summary["status"] = "complete"
    write_json(output / "run_summary.json", summary)


def run(
    episode, prompts_path, output, checkpoint, config, count=None, source=None, start=0
):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.parent / (output.name + ".lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another tracker is writing {output}") from error
        return _run(
            episode, prompts_path, output, checkpoint, config, count, source, start
        )


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int)
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start frame in each camera; output retains original indices",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/sam2.1_hiera_large.pt")
    )
    parser.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    args = parser.parse_args()
    run(
        args.episode,
        args.prompts,
        args.output,
        args.checkpoint,
        args.config,
        args.count,
        args.source,
        args.start,
    )


if __name__ == "__main__":
    main()
