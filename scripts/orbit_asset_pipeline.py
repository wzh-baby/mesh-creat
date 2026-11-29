"""Resume a reviewed monocular orbit from photographic reconstruction through simulation."""

import argparse
import fcntl
import json
import os
import subprocess
from contextlib import nullcontext
from pathlib import Path

from raw_stage_cache import Stages
from sam3d_common import ROOT, digest
from video_observations import register, sample


def run(source, output, config_file, plan, fidelity="agent", forced=(), overrides=None, selectors=(), collision_only=False):
    import numpy as np
    import trimesh
    from calibrated_geometry import register as register_mesh, write_asset
    from orbit_surface import observations
    from agent_asset_plan import observe_instance
    from raw_asset_pipeline import code, finish_instance, checkpoint_files
    from asset_delivery import deliver_batch
    from target_observations import propose, select_instances
    from run_observed_asset import runtime_environment
    from sam3d_common import DEFAULT_WEIGHTS
    from tracking_spec import write_json
    from fidelity_review import NeedsReview
    source_hash = digest(source)
    config_file = config_file or ROOT / "configs/video" / f"{source_hash}.json"
    cfg = json.loads(config_file.read_text()) if config_file.is_file() else {"frame_step": 10}
    scripts = ROOT / "scripts"
    stages = Stages(output, source, source_hash, plan)
    images, cameras, masks = [output / key for key in ("frames", "cameras", "masks")]

    def frames():
        sample(source, images, cfg["frame_step"])

    def poses():
        register(images, cameras)

    def track():
        subprocess.run(
            [
                os.environ["DATA_PYTHON"],
                scripts / "video_observations.py",
                images,
                masks,
                config_file,
            ],
            check=True,
        )

    def track_planes():
        target = output / "plane_masks"
        target.mkdir()
        for i in range(len(cfg["surface_planes"])):
            subprocess.run(
                [
                    os.environ["DATA_PYTHON"],
                    scripts / "video_observations.py",
                    images,
                    target / str(i),
                    config_file,
                    "--plane",
                    str(i),
                ],
                check=True,
            )

    def reference_surface():
        from orbit_surface import reconstruct

        reconstruct(output, {**cfg, "scale_m_per_sfm_unit": scale})

    def impl(name):
        return digest(scripts / name)

    stages.stage(
        "frames",
        [source_hash, cfg["frame_step"], impl("video_observations.py")],
        [],
        ["frames"],
        frames,
    )
    stages.stage(
        "cameras", impl("video_observations.py"), ["frames"], ["cameras"], poses
    )
    selection = output / "target-selection"
    inventory = selection / "prompts.json"
    def discover():
        rows = [dict(camera="orbit", frame=int(p.stem), rgb=str(p)) for p in sorted(images.glob("*.jpg"))]
        write_json(inventory, propose(rows, selection))
    stages.stage("target_selection", code("target_observations", "observe_articulation"),
                 ["frames"], ["target-selection"], discover)
    if plan and (not inventory.exists() or "target_selection" in stages.pending):
        stages_after_collision = ["collision_delivery"] if collision_only else ["usdcraft", "physics", "preview", "fidelity"]
        print(json.dumps(dict(stages=stages.decisions, per_object=["masks", "surface", "conditions",
                         "decision", "sam3d", "geometry", "refinement", "structure", "collision",
                         *stages_after_collision, "package"]), indent=2))
        return
    all_targets = json.loads(inventory.read_text())["targets"]
    targets = select_instances(all_targets, selectors)
    names = {target["name"] for target in targets}
    if forced is True:
        forced = ["all"]
    forced = set(forced or ())
    if ((forced - {"all"}) | set(overrides or {})) - names:
        raise ValueError(f"Unknown selected instance in overrides; expected {sorted(names)}")
    stages.data["objects"] = sorted(names)
    def calibrate():
        if "scale_m_per_sfm_unit" in cfg:
            scale = cfg["scale_m_per_sfm_unit"]
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid scene scale")
            return scale
        if not cfg.get("seeds") or not cfg.get("width_reference"):
            raise ValueError("Metric orbit reconstruction requires a scene scale or reviewed width reference")
        stages.stage(
            "masks",
            [
                cfg["seeds"],
                impl("video_observations.py"),
                digest(ROOT / "checkpoints/sam2.1_hiera_large.pt"),
            ],
            ["frames"],
            ["masks"],
            track,
        )
        scale_file = output / "scene-scale.json"
        def measure():
            from orbit_surface import reconstruct
            measured = reconstruct(output, {"width_reference": cfg["width_reference"]}, scale_only=True)
            write_json(scale_file, {"scale_m_per_sfm_unit": measured})
        stages.stage("reference_scale", [cfg["width_reference"], impl("orbit_surface.py")],
                     ["cameras", "masks"], [scale_file.name], measure)
        return json.loads(scale_file.read_text())["scale_m_per_sfm_unit"] if scale_file.exists() else None

    def build_reference_surface():
        masks_deps = ["cameras", "masks", "reference_scale"]
        if cfg.get("surface_planes"):
            stages.stage(
                "plane_masks",
                [
                    [s["seeds"] for s in cfg["surface_planes"]],
                    impl("video_observations.py"),
                ],
                ["frames"],
                ["plane_masks"],
                track_planes,
            )
            masks_deps.append("plane_masks")
        stages.stage(
            "surface",
            [
                cfg["width_reference"],
                impl("orbit_surface.py"),
                impl("orbit_planes.py"),
                cfg.get("surface_planes", []),
            ],
            masks_deps,
            ["surface"],
            reference_surface,
        )

    # Only the calibration object uses its measured width. Every target inherits the same SfM scale.
    scale_error = None
    try:
        scale = calibrate()
    except Exception as exc:
        scale_error = str(exc)
    reference_id = None
    if "scale_m_per_sfm_unit" not in cfg and not scale_error and not plan:
        import cv2
        scores = []
        for item in select_instances(all_targets):
            overlaps = []
            for observation in item["observations"]:
                mask_path = masks / f"{observation['frame']:06}.png"
                if not mask_path.exists():
                    continue
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                x, y, w, h = cv2.boundingRect(mask)
                a, b, c, d = observation["box"]
                area = max(0, min(x+w, c)-max(x, a)) * max(0, min(y+h, d)-max(y, b))
                overlaps.append(area / max(1, w*h + (c-a)*(d-b) - area))
            if overlaps:
                scores.append((float(np.median(overlaps)), item["name"]))
        scores.sort(reverse=True)
        if scores and scores[0][0] > 0.8 and (len(scores) == 1 or scores[0][0] - scores[1][0] > 0.15):
            reference_id = scores[0][1]

    env = runtime_environment(ROOT / "checkpoints/sam3d-runtime")
    env.setdefault("USDCRAFT_OUTPUT_ROOT", str(output))

    def worker(runtime, script, *args):
        subprocess.run([env[runtime], scripts / script, *map(str, args)], cwd=ROOT, env=env, check=True)

    def process(item):
        if scale_error:
            raise ValueError(scale_error)
        if not item["observations"]:
            raise NeedsReview("No grounded seed views for this instance")
        name = item["name"]
        folder = output / name
        stage = stages.object_stage(name)

        surface_root, surface_stage = output, "surface"
        if name == reference_id:
            build_reference_surface()
        else:
            from orbit_surface import reconstruct
            surface_root, surface_stage = folder, name + "/surface"
            def segment():
                seeds = folder / "seeds.json"
                write_json(seeds, {"seeds": item["observations"]})
                worker("DATA_PYTHON", "video_observations.py", images, folder / "masks", seeds)
            stage("masks", [item["observations"], impl("video_observations.py"),
                            checkpoint_files([ROOT / "checkpoints/sam2.1_hiera_large.pt"])],
                  ["frames"], ["seeds.json", "masks"], segment)
            stage("surface", [scale, impl("orbit_surface.py")], ["cameras", name + "/masks"],
                  ["surface"], lambda: reconstruct(folder, {"scale_m_per_sfm_unit": scale}, output))

        def conditions():
            poses = json.loads((surface_root / "surface/evidence.json").read_text())["registered_poses"]
            cams = json.loads((cameras / "cameras.json").read_text())["views"]
            keys = sorted(poses)
            selected = [keys[i] for i in np.linspace(0, len(keys)-1, min(len(keys), 12), dtype=int)]
            rows = [dict(id=Path(key).stem, frame=int(Path(key).stem), camera="orbit", rgb=str(images / key),
                         mask=str(surface_root / "masks" / (Path(key).stem + ".png")), intrinsics=cams[key]["K"],
                         world_to_camera=poses[key]) for key in selected]
            train = [row for i, row in enumerate(rows) if i % 4 != 2]
            held = [row for i, row in enumerate(rows) if i % 4 == 2]
            write_json(folder / "conditions.json", dict(object=name, views=train, verification_views=held,
                       same_object_state=True, output=str(folder / "sam3d"), seeds=[42],
                       quality=dict(texture_size=1024, simplify=0.95, fill_holes=False)))
        stage("conditions", impl("orbit_asset_pipeline.py"), [surface_stage], ["conditions.json"], conditions)
        config = folder / "conditions.json"
        cfg_views = json.loads(config.read_text()) if config.exists() else {"views": [], "verification_views": []}
        target = dict(name=name, label=item["label"], views=cfg_views["views"], verification_views=cfg_views["verification_views"])
        whole_rigid = "all" in forced or name in forced

        def decide():
            all_rows = sorted(target["views"] + target["verification_views"], key=lambda r: r["frame"])
            observe_instance(folder / "decision", target, all_rows, whole_rigid)
        stage("decision", [code("agent_asset_plan", "observe_articulation"), whole_rigid], [name + "/conditions"], ["decision"], decide)
        stage("sam3d", [code("run_sam3d_multiview", "multiview_inputs", "multiview_fusion", "sam3d_quality"),
                        checkpoint_files(DEFAULT_WEIGHTS.glob("*"))], [name + "/conditions"], ["sam3d"],
              lambda: worker("MESH_PYTHON", "run_sam3d_multiview.py", config, "--mode", "consensus"))
        def metric():
            reference = trimesh.load(surface_root / "surface/mesh.glb", force="mesh", process=False)
            initial = trimesh.load(folder / "sam3d/consensus-seed42/mesh.glb", force="mesh", process=False)
            mesh = register_mesh(initial, np.unique(reference.vertices, axis=0))
            selected = {r["frame"]: r for r in target["views"]}
            views = [v for v in observations(surface_root, output) if v.frame in selected]
            for v in views:
                v.camera_from_asset = np.asarray(selected[v.frame]["world_to_camera"])
            write_asset(folder, mesh, views, dict(operator="sam3d_registered_to_metric_visual_hull",
                                                  world_from_asset=np.eye(4).tolist()))
        stage("geometry", code("calibrated_geometry", "photo_bake", "orbit_surface"),
              [name + "/sam3d", surface_stage], ["metric"], metric)
        finish_instance(folder, target, stage, worker, (overrides or {}).get(name, {}), fidelity, collision_only)

    delivery = deliver_batch(output, stages, targets, process, fidelity,
                             batch_name="asset.zip" if len(targets) == 1 else "assets.zip",
                             collision_only=collision_only)
    print(json.dumps(stages.decisions, indent=2))
    if not plan:
        print(output / "delivery.json")
        if "archive" in delivery:
            print(output / delivery["archive"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--whole-rigid", action="append", nargs="?", const="all", default=[])
    parser.add_argument("--target", action="append", default=[])
    parser.add_argument("--physics-overrides", type=Path)
    parser.add_argument("--collision-only", action="store_true")
    parser.add_argument("--video-config", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--fidelity-review", choices=("agent", "evidence"), default="agent")
    a = parser.parse_args()
    if not a.plan:
        a.output.mkdir(parents=True, exist_ok=True)
    with nullcontext() if a.plan else (a.output / ".run.lock").open("a") as lock:
        if lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
        run(a.source, a.output, a.video_config, a.plan, a.fidelity_review, a.whole_rigid,
            json.loads(a.physics_overrides.read_text()) if a.physics_overrides else None, a.target, a.collision_only)
