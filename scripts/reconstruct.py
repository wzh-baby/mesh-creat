"""Reconstruct all semantic targets with SAM3D, a rigid pose, and uniform scale."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from tracking_spec import (
    load_spec,
    object_directory,
    write_json,
    FIXED_CAMERAS,
    POLICY,
    validate_episode_source,
)

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve(base, value):
    path = Path(value)
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def synchronized_frame(base, camera, reference_frame):
    import numpy as np

    def timestamps(name):
        return np.loadtxt(
            base / "timestamps" / f"{name}.csv",
            delimiter=",",
            skiprows=1,
            dtype=np.int64,
            ndmin=2,
        )[:, 1]

    ref = timestamps("RGBD_0_color")
    if not 0 <= reference_frame < len(ref):
        raise ValueError(f"Reference frame out of range: {reference_frame}")
    ts = timestamps(camera)
    index = int(np.argmin(abs(ts - ref[reference_frame])))
    if abs(int(ts[index]) - int(ref[reference_frame])) > 20:
        raise ValueError(f"No synchronized {camera} frame for RGBD0 f{reference_frame}")
    return index


def build_plan(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    base = path.parent
    episode = resolve(base, config["episode"])
    prompts = resolve(base, config["prompts"])
    masks = resolve(base, config["masks"])
    output = resolve(base, config["output"])
    audit = json.loads((episode / "audit.json").read_text())
    calibration = resolve(
        base, config.get("calibration_directory", episode / "cross_camera_calibration")
    )
    for required in (
        episode / "calibration.json",
        calibration / "camera_to_RGBD0.json",
        calibration / "transform_convention_check.json",
    ):
        if not required.is_file():
            raise ValueError(f"Missing calibration input: {required}")
    document, objects, _ = load_spec(prompts, source=Path(audit["source"]))
    validate_episode_source(document, audit)
    # This entry point always requires the entire HDF5-derived target set.
    if "objects" not in document:
        raise ValueError(
            "Use pipeline.py targets to create a semantic multi-object specification"
        )
    overrides = config.get("objects", {})
    unknown = set(overrides) - {obj["target_key"] for obj in objects}
    if unknown:
        raise ValueError(f"Unknown object override keys: {sorted(unknown)}")
    legacy_masks = config.get("mask_layout", "semantic") == "legacy"
    if legacy_masks and len(objects) != 1:
        raise ValueError(
            "Legacy mask layout is valid only for a single semantic object"
        )
    if config.get("mask_layout", "semantic") not in ("legacy", "semantic"):
        raise ValueError("mask_layout must be semantic or legacy")
    jobs = []
    for obj in objects:
        settings = {**config, **overrides.get(obj["target_key"], {})}
        fit = settings.get("fit_cameras", POLICY["default_fit_cameras"])
        if (
            len(fit) != 2
            or len(set(fit)) != 2
            or any(c not in FIXED_CAMERAS for c in fit)
        ):
            raise ValueError("Pose initialization requires two distinct fixed cameras")
        frame = int(settings["fit_frame"])
        validation = list(map(int, settings.get("validation_frames", [])))
        if validation and settings.get("static_validation") is not True:
            raise ValueError(
                "validation_frames reuse the same object pose; set static_validation=true only for a verified static interval"
            )
        if frame in validation or len(set(validation)) != len(validation):
            raise ValueError(
                "Validation frames must be distinct from the fitting frame"
            )
        mask_root = (
            resolve(base, settings["mask_directory"])
            if "mask_directory" in settings
            else object_directory(masks, obj, legacy_masks)
        )
        seed_root = object_directory(prompts.parent, obj, False)
        if "seed_directory" in settings:
            seed_root = resolve(base, settings["seed_directory"])
        frames = {}
        for camera in fit:
            index = synchronized_frame(episode, camera, frame)
            frames[camera] = index
            if not (mask_root / camera / "masks" / f"{index:06}.png").is_file():
                raise ValueError(
                    f'Missing fitting mask for {obj["name"]}: {camera} f{index}'
                )
        cameras = settings.get("candidate_cameras", POLICY["default_candidate_cameras"])
        if any(c not in FIXED_CAMERAS for c in cameras) or len(set(cameras)) != len(
            cameras
        ):
            raise ValueError("Candidate cameras must be distinct fixed cameras")
        candidates = []
        requested_frame = settings.get("candidate_frame")
        for camera in cameras:
            seeds = obj["streams"].get(camera, [])
            if requested_frame is not None:
                seeds = [s for s in seeds if s["frame_index"] == requested_frame]
            if not seeds:
                continue
            seed = min(seeds, key=lambda s: s["frame_index"])
            if not seed.get("mask_path"):
                raise ValueError(
                    "Run pipeline.py seeds first: reconstruction requires reviewed masks"
                )
            mask = Path(seed["mask_path"])
            if not mask.is_file():
                raise ValueError(f"Missing reviewed mask {mask}")
            reuse = settings.get("candidate_models", {}).get(camera)
            candidates.append(
                {
                    "camera": camera,
                    "frame": seed["frame_index"],
                    "mask": str(mask),
                    "rgb": (
                        str(mask.parent / "rgb.png")
                        if (mask.parent / "rgb.png").exists()
                        else None
                    ),
                    "reuse_model": str(resolve(base, reuse)) if reuse else None,
                }
            )
        if not candidates:
            raise ValueError(
                f'No reviewed candidate inputs for {obj["name"]}; '
                "check candidate_cameras and candidate_frame"
            )
        depth_roots = [
            str(resolve(episode, d)) for d in settings.get("depth_roots", [])
        ]
        allow_incomplete_depth = settings.get("allow_incomplete_depth", False)
        if not depth_roots and not allow_incomplete_depth:
            raise ValueError(
                "Set depth_roots explicitly (original uncorrected stereo estimates)"
            )
        if not all(Path(d).is_dir() for d in depth_roots):
            raise ValueError("A configured depth directory does not exist")
        for camera, index in frames.items():
            if camera.startswith("RGBD") and not any(
                (
                    Path(d) / camera.removesuffix("_color") / f"frame_{index:06}.npz"
                ).exists()
                for d in depth_roots
            ) and not allow_incomplete_depth:
                raise ValueError(
                    f"Missing synchronized fitting depth: {camera} f{index}; run depth stage for this frame"
                )
        initial_pose = settings.get("initial_pose")
        if initial_pose:
            initial_pose = resolve(base, initial_pose)
            if not initial_pose.is_file():
                raise ValueError(f"Missing initial pose: {initial_pose}")
        fixed_scale = settings.get("fixed_scale")
        if fixed_scale is not None and (
            not isinstance(fixed_scale, (float, int))
            or not math.isfinite(fixed_scale)
            or fixed_scale <= 0
        ):
            raise ValueError("fixed_scale must be a positive finite number")
        jobs.append(
            {
                "object_id": obj["object_id"],
                "target_key": obj["target_key"],
                "name": obj["name"],
                "directory": str(output / "objects" / f'object_{obj["object_id"]:03d}'),
                "mask_directory": str(mask_root.resolve()),
                "seed_directory": str(seed_root.resolve()),
                "fit_frame": frame,
                "fit_cameras": fit,
                "fit_camera_frames": frames,
                "validation_frames": validation,
                "depth_roots": depth_roots,
                "allow_incomplete_depth": allow_incomplete_depth,
                "candidates": candidates,
                "reference": (
                    str(resolve(base, settings["reference"]))
                    if settings.get("reference")
                    else None
                ),
                "initial_pose": str(initial_pose) if initial_pose else None,
                "fixed_scale": fixed_scale,
                "pose_steps": int(settings.get("pose_steps", 240)),
            }
        )
        if jobs[-1]["pose_steps"] < 1:
            raise ValueError("pose_steps must be positive")
    return {
        "config": str(path),
        "config_sha256": sha256(path),
        "episode": str(episode),
        "episode_sha256": audit["sha256"],
        "calibration_directory": str(calibration),
        "prompts": str(prompts),
        "output": str(output),
        "objects": jobs,
    }


def candidate_score(report, fit_frame, fit_cameras, allow_incomplete_depth=False):
    rows = [
        r
        for r in report["records"]
        if r["reference_frame"] == fit_frame and r["camera"] in fit_cameras
    ]
    if len(rows) != len(fit_cameras) or any(
        r.get("status") != "evaluated" for r in rows
    ):
        raise ValueError("Incomplete candidate training-view evaluation")
    iou = sum(r["silhouette_iou"] for r in rows) / len(rows)
    depths = [
        r["depth_median_abs_mm"]
        for r in rows
        if r.get("depth_median_abs_mm") is not None
    ]
    missing_depth = [
        r["camera"] for r in rows
        if r["camera"].startswith("RGBD") and r.get("depth_median_abs_mm") is None
    ]
    if missing_depth and not allow_incomplete_depth:
        raise ValueError("No valid RGBD depth overlap for candidate scoring")
    penalties = [min(d / 20, 5) for d in depths] + [5] * len(missing_depth)
    penalty = sum(penalties) / len(penalties) if penalties else 0
    return {
        "mean_fit_iou": iou,
        "fit_depth_median_abs_mm": depths,
        "fit_depth_unavailable": missing_depth,
        "cost": 1 - iou + 0.008 * penalty,
    }


def link(source, destination):
    if source.exists():
        destination.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def run_plan(plan):
    output = Path(plan["output"])
    # Refuse accidental overwrite; existing results remain usable and immutable.
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    manifest = {
        "status": "running",
        "objects": [],
        "source": plan["episode"],
        "reference_used_for_reconstruction": False,
    }
    write_json(output / "manifest.json", manifest)
    episode = Path(plan["episode"])
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "4")

    def run(script, arguments, log):
        command = [sys.executable, str(ROOT / "scripts" / script), *map(str, arguments)]
        print(script, " ".join(map(str, arguments)), flush=True)
        with Path(log).open("w") as handle:
            subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
            )

    def evaluate(folder, job, context, frames, cameras=None):
        cases = [
            {
                "reference_frame": f,
                "pose_file": str(folder / "pose.json"),
                "role": (
                    "fit_views_and_heldout_cameras"
                    if f == job["fit_frame"]
                    else "heldout_static_time"
                ),
                "pose_source": "Fixed fitted object pose; validation frames do not modify it",
            }
            for f in frames
        ]
        config = {
            "base": str(context),
            "output": str(folder / "projection"),
            "object": job["name"],
            "mesh": str(folder / "mesh.glb"),
            "depth_roots": job["depth_roots"],
            "cases": cases,
        }
        if cameras is not None:
            config["cameras"] = cameras
        write_json(folder / "projection_config.json", config)
        run(
            "evaluate_multiview.py",
            [folder / "projection_config.json"],
            folder / "evaluate.log",
        )
        return json.loads((folder / "projection/report.json").read_text())

    try:
        for job in plan["objects"]:
            folder = Path(job["directory"])
            folder.mkdir(parents=True)
            context = folder / "context"
            context.mkdir()
            for name in [
                "audit.json",
                "calibration.json",
                "timestamps",
                "frames",
                "videos",
                "validation_frame_cache",
            ]:
                link(episode / name, context / name)
            link(
                Path(plan["calibration_directory"]),
                context / "cross_camera_calibration",
            )
            link(Path(job["mask_directory"]), context / "masks")
            link(Path(job["seed_directory"]), context / "seeds")
            candidates = []
            for candidate in job["candidates"]:
                camera = candidate["camera"]
                dest = folder / "candidates" / camera
                dest.mkdir(parents=True)
                inputs = dest / "input"
                inputs.mkdir()
                shutil.copy2(candidate["mask"], inputs / "mask.png")
                if candidate["rgb"]:
                    shutil.copy2(candidate["rgb"], inputs / "rgb.png")
                else:
                    import cv2
                    from PIL import Image
                    from check_camera_frames import read_frame

                    audit = json.loads((episode / "audit.json").read_text())
                    rgb = read_frame(context, camera, candidate["frame"], audit)
                    Image.fromarray(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)).save(
                        inputs / "rgb.png"
                    )
                model = dest / "sam3d"
                if candidate["reuse_model"]:
                    source = Path(candidate["reuse_model"])
                    meta = json.loads((source / "run.json").read_text())
                    if (
                        meta.get("status") != "candidate_generated"
                        or meta.get("seed") != 42
                    ):
                        raise ValueError(f"Invalid cached SAM3D run: {source}")
                    if any(
                        meta["input_sha256"][name] != sha256(inputs / name)
                        for name in ["rgb.png", "mask.png"]
                    ):
                        raise ValueError(
                            f"Cached model inputs differ from reviewed inputs: {source}"
                        )
                    model.mkdir()
                    for name in ["mesh.glb", "prediction_arrays.npz", "run.json"]:
                        shutil.copy2(source / name, model / name)
                    write_json(
                        model / "reuse.json",
                        {"source": str(source), "input_hashes_verified": True},
                    )
                else:
                    run(
                        "run_sam3d.py",
                        ["--input", inputs, "--output", model],
                        dest / "generate.log",
                    )
                aligned = dest / "aligned"
                args = [
                    context,
                    "--model",
                    model,
                    "--main-camera",
                    camera,
                    "--output",
                    aligned,
                    "--frame",
                    job["fit_frame"],
                    "--steps",
                    job["pose_steps"],
                    "--fit-cameras",
                    *job["fit_cameras"],
                    "--depth-roots",
                    *job["depth_roots"],
                ]
                if job["initial_pose"]:
                    args += ["--initial", job["initial_pose"]]
                if job["fixed_scale"] is not None:
                    args += ["--fixed-scale", job["fixed_scale"]]
                run("fit_mesh_pose.py", args, dest / "fit.log")
                (aligned / "mesh_metric.glb").rename(aligned / "mesh.glb")
                result = {
                    "camera": camera,
                    "frame": candidate["frame"],
                    "directory": str(aligned),
                }
                if len(job["candidates"]) > 1:
                    report = evaluate(
                        aligned, job, context, [job["fit_frame"]], job["fit_cameras"]
                    )
                    result.update(
                        candidate_score(
                            report,
                            job["fit_frame"],
                            job["fit_cameras"],
                            job["allow_incomplete_depth"],
                        )
                    )
                candidates.append(result)
            selected = min(candidates, key=lambda c: c.get("cost", 0))
            write_json(
                folder / "selection.json",
                {
                    "selected": selected,
                    "candidates": candidates,
                    "reference_used": False,
                    "rule": (
                        "single reviewed candidate"
                        if len(candidates) == 1
                        else "minimum 1-mean fitting IoU + .008*mean(min(depth median mm/20,5))"
                    ),
                },
            )
            for name in ("mesh.glb", "pose.json"):
                shutil.copy2(Path(selected["directory"]) / name, folder / name)
            evaluate(folder, job, context, [job["fit_frame"], *job["validation_frames"]])
            run(
                "preview_mesh.py",
                [folder / "mesh.glb", folder / "preview.jpg"],
                folder / "preview.log",
            )
            # Only now is the reference mesh opened. It cannot influence model selection.
            if job["reference"]:
                run(
                    "compare_reference_mesh.py",
                    [
                        folder / "mesh.glb",
                        job["reference"],
                        folder / "reference_comparison",
                    ],
                    folder / "reference.log",
                )
            manifest["objects"].append(
                {
                    "object_id": job["object_id"],
                    "target_key": job["target_key"],
                    "name": job["name"],
                    "selected_camera": selected["camera"],
                    "selected_frame": selected["frame"],
                    "mesh": str(folder / "mesh.glb"),
                    "pose": str(folder / "pose.json"),
                    "preview": str(folder / "preview.jpg"),
                    "report": str(folder / "projection/report.json"),
                }
            )
            write_json(output / "manifest.json", manifest)
        manifest["status"] = "complete"
        write_json(output / "manifest.json", manifest)
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        write_json(output / "manifest.json", manifest)
        raise
    return manifest


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("config", type=Path)
    p.add_argument(
        "--plan",
        action="store_true",
        help="Validate inputs and print plan without generating outputs or loading models",
    )
    args = p.parse_args()
    plan = build_plan(args.config)
    if args.plan:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    print(json.dumps(run_plan(plan), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
