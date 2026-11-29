"""Create SAM2 mask prompts and calibrated envelope depth for same-state views."""

import argparse
import itertools
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from articulation_views import EpisodeViews
from tracking_spec import write_json

ROOT = Path(__file__).resolve().parents[1]


def prepare(episode, obs, out):
    from articulation_fit import Housing

    views = EpisodeViews(episode)
    housing = Housing(views, obs["corners"])
    cams = list(obs.get("whole_views", obs["corners"]))
    rest = obs["rest"]
    frames = views.frames(dict.fromkeys(cams, [rest]), out / "frames")
    rows = []
    for cam in cams:
        frame = frames[cam, rest]
        rgb = cv2.imread(frame["rgb"])
        shape = rgb.shape[:2]
        corners = np.array(list(itertools.product([0, 1], repeat=3))) * housing.size
        hull = cv2.convexHull(housing.project(cam, corners).round().astype("int32"))
        envelope = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(envelope, hull, 255)
        cv2.imwrite(str(out / f"{cam}-prior.png"), envelope)
        k, d, r, t = views.cameras[cam]
        rot = cv2.Rodrigues(r)[0]
        u, v = np.nonzero(envelope)[::-1]
        normalized = cv2.undistortPoints(
            np.stack([u, v], 1).astype(float)[:, None], k, d
        )[:, 0]
        rays = np.c_[normalized, np.ones(len(u))] @ rot @ housing.rotation
        origin = (-rot.T @ t - housing.translation) @ housing.rotation
        with np.errstate(divide="ignore"):
            distances = np.maximum.reduce(
                np.minimum(-origin / rays, (housing.size - origin) / rays), axis=1
            )
        depth = np.full(shape, np.median(distances), np.float32)
        depth[v, u] = distances
        np.save(out / f"{cam}-depth.npy", depth)
        rows.append(
            dict(
                id=cam,
                frame=frame["frame"],
                timestamp_ms=frame["timestamp_ms"],
                rgb=frame["rgb"],
                mask=str(out / f"{cam}-mask.png"),
                depth=str(out / f"{cam}-depth.npy"),
                intrinsics=k.tolist(),
                distortion=d.tolist(),
                regions=exclusions(obs, cam, rest, out),
            )
        )
    cfg = dict(
        object=obs["target_key"],
        views=rows,
        same_object_state=True,
        output=str(out.parent / "sam3d"),
        depth_source="calibrated rectangular envelope prior (inferred)",
        quality=dict(texture_size=1024, simplify=0.95, fill_holes=False),
        anchor_weight=2,
        seeds=[42],
    )
    write_json(out / "conditions.json", cfg)


def exclusions(obs, cam, ref, out):
    return [
        dict(
            point=item["point"],
            exclude=True,
            label=item["label"],
            mask=str(out / f"{cam}-{ref}-excluded-{i}.png"),
        )
        for i, item in enumerate(obs.get("exclusions", {}).get(cam, []))
        if ref in item["refs"]
    ]


def segment(path):
    import torch

    sys.path.insert(0, str(ROOT / "third_party/sam2"))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    predictor = SAM2ImagePredictor(
        build_sam2(
            "configs/sam2.1/sam2.1_hiera_l.yaml",
            str(ROOT / "checkpoints/sam2.1_hiera_large.pt"),
        )
    )
    for row in json.loads(path.read_text())["views"]:
        image = cv2.imread(row["rgb"])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            for prompt in row.get("regions", []):
                prefix = Path(prompt["mask"])
                if prompt.get("point") is not None:
                    point = np.asarray(prompt["point"]) * image.shape[1::-1]
                    masks, conf, _ = predictor.predict(
                        point_coords=point[None],
                        point_labels=np.ones(1),
                        multimask_output=True,
                    )
                    selected = masks[np.argmax(conf)].astype(bool)
                else:
                    prior = cv2.imread(prompt["prior"], 0) > 0
                    y, x = np.where(prior)
                    masks, _, _ = predictor.predict(
                        box=np.array([x.min(), y.min(), x.max(), y.max()]),
                        multimask_output=True,
                    )
                    masks = masks.astype(bool)
                    scores = [(m & prior).sum() / (m | prior).sum() for m in masks]
                    selected = masks[np.argmax(scores)]
                    if max(scores) < prompt.get("min_iou", 0.25):
                        selected = np.zeros_like(prior)
                cv2.imwrite(str(prefix), selected.astype(np.uint8) * 255)
            if row.get("mask"):
                prior = cv2.imread(str(path.parent / (row["id"] + "-prior.png")), 0) > 0
                y, x = np.where(prior)
                masks, _, _ = predictor.predict(
                    box=np.array([x.min(), y.min(), x.max(), y.max()]),
                    multimask_output=True,
                )
                masks = masks.astype(bool)
                scores = [(m & prior).sum() / (m | prior).sum() for m in masks]
                mask = masks[np.argmax(scores)].copy()
                for region in row.get("regions", []):
                    if region.get("exclude"):
                        mask &= cv2.imread(region["mask"], 0) == 0
                if (mask & prior).sum() / (mask | prior).sum() < 0.75:
                    raise ValueError(
                        f"{row['id']}: SAM2 disagrees with registered object silhouette"
                    )
                cv2.imwrite(row["mask"], mask.astype(np.uint8) * 255)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("conditions", type=Path)
    segment(parser.parse_args().conditions)
