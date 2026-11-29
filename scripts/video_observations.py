"""Sample a static-object orbit video, recover cameras and track the reviewed target."""

import argparse
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np


def sample(source, folder, step):
    if type(step) is not int or step < 1:
        raise ValueError("frame_step must be a positive integer")
    folder.mkdir(parents=True)
    cap = cv2.VideoCapture(str(source))
    i = 0
    try:
        while cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                if not ok or not cv2.imwrite(str(folder / f"{i:06}.jpg"), frame):
                    raise IOError(f"Cannot save video frame {i}")
            i += 1
    finally:
        cap.release()
    if len(list(folder.glob("*.jpg"))) < 8:
        raise ValueError("An orbit reconstruction needs at least eight sampled views")


def register(images, output):
    import pycolmap as pc
    from tracking_spec import write_json

    output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        db = str(Path(scratch) / "features.db")
        extraction = pc.FeatureExtractionOptions()
        extraction.num_threads = 8
        extraction.sift.max_num_features = 4096
        pc.extract_features(
            db,
            str(images),
            camera_mode=pc.CameraMode.SINGLE,
            camera_model="SIMPLE_PINHOLE",
            extraction_options=extraction,
            device=pc.Device.cpu,
        )
        matching = pc.FeatureMatchingOptions()
        matching.num_threads = 8
        pairing = pc.SequentialPairingOptions()
        pairing.overlap = 7
        pc.match_sequential(
            db, matching_options=matching, pairing_options=pairing, device=pc.Device.cpu
        )
        options = pc.IncrementalPipelineOptions()
        options.num_threads = 8
        options.random_seed = 42
        models = pc.incremental_mapping(db, str(images), scratch, options)
        if not models:
            raise ValueError("Could not recover cameras from the video")
        model = max(models.values(), key=lambda m: m.num_reg_images())
        if model.num_reg_images() < max(8, 0.75 * len(list(images.glob("*.jpg")))):
            raise ValueError("Insufficient connected camera coverage")
        rows = {}
        for im in model.images.values():
            rows[im.name] = dict(
                K=model.camera(im.camera_id).calibration_matrix().tolist(),
                pose=im.cam_from_world().matrix().tolist(),
            )
        write_json(
            output / "cameras.json",
            dict(
                views=rows,
                mean_reprojection_error_px=model.compute_mean_reprojection_error(),
            ),
        )
        pts = [
            p.xyz
            for p in model.points3D.values()
            if p.error < 2 and p.track.length() >= 4
        ]
        np.save(output / "landmarks.npy", np.array(pts))


def segment(images, output, config):
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    root = Path(__file__).resolve().parents[1]
    paths = sorted(images.glob("*.jpg"))
    shape = np.array(cv2.imread(str(paths[0])).shape[1::-1])
    frame_ids = [int(p.stem) for p in paths]
    predictor = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        str(root / "checkpoints/sam2.1_hiera_large.pt"),
    )
    output.mkdir(parents=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(video_path=str(images), offload_video_to_cpu=True)
        starts = []
        for seed in config["seeds"]:
            i = frame_ids.index(seed["frame"])
            starts.append(i)
            if "box" in seed:
                # Discovery records pixel coordinates in the sampled source frame.
                box = np.asarray(seed["box"], dtype=np.float32)
                if box.shape != (4,) or not np.all(box[:2] < box[2:]) or not np.all(
                    (box >= 0) & (box <= np.tile(shape - 1, 2))
                ):
                    raise ValueError("Invalid seed box")
                predictor.add_new_points_or_box(state, i, 1, box=box)
                continue
            pos, neg = seed["positive"], seed.get("negative", [])
            pts = np.asarray(pos + neg)
            if not pos or not np.isfinite(pts).all() or np.any((pts < 0) | (pts > 1)):
                raise ValueError("Seed points must be normalized image coordinates")
            predictor.add_new_points_or_box(
                state,
                i,
                1,
                points=pts * (shape - 1),
                labels=[1] * len(pos) + [0] * len(neg),
            )
        directions = [(min(starts), False)]
        if min(starts):
            directions.append((min(starts), True))
        for start, reverse in directions:
            for i, _, logits in predictor.propagate_in_video(
                state, start_frame_idx=start, reverse=reverse
            ):
                mask = (logits[0, 0] > 0).cpu().numpy().astype(np.uint8) * 255
                if not cv2.imwrite(
                    str(output / paths[i].with_suffix(".png").name), mask
                ):
                    raise IOError("Cannot save target mask")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("--plane", type=int)
    args = p.parse_args()
    config = json.loads(args.config.read_text())
    segment(
        args.images,
        args.output,
        config if args.plane is None else config["surface_planes"][args.plane],
    )
