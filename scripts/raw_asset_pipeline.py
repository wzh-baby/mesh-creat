"""Run each detected tabletop target through the shared asset stages."""

import argparse
import fcntl
import inspect
import json
import os
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from asset_delivery import deliver_batch
import raw_legacy
from fidelity_review import NeedsReview
from raw_recording import calibration, metadata, sample
from raw_stage_cache import Stages, choose_output, read, signature
from run_observed_asset import ROOT, runtime_environment
from sam3d_common import DEFAULT_WEIGHTS, digest
from scipy.ndimage import distance_transform_edt
from tracking_spec import write_json


def prepare_views(rows, folder):
    for row in rows:
        depth = np.load(row["depth"])
        valid = (depth > 0.05) & np.isfinite(depth)
        mask = cv2.imread(row["mask"], 0) > 0
        row["measured_depth"] = row["depth"]
        for region in (mask, ~mask):
            if not np.any(region & valid):
                raise ValueError(
                    "Observation has no valid depth on one side of its silhouette"
                )
            missing = region & ~valid
            nearest = distance_transform_edt(
                ~(region & valid), return_distances=False, return_indices=True
            )
            depth[missing] = depth[tuple(nearest[:, missing])]
        path = folder / (row["id"] + "-condition.npy")
        np.save(path, depth)
        row["depth"] = str(path)


def code(*modules):
    return {m: digest(ROOT / "scripts" / (m + ".py")) for m in modules}


def checkpoint_files(paths):
    # Weights are immutable installations, potentially many GiB. Include replacement
    # and in-place modification identities without re-reading them on a cache hit.
    return [
        (str(p.resolve()), p.stat().st_size, p.stat().st_ctime_ns)
        for p in sorted(paths)
        if p.is_file()
    ]


def run(
    source,
    output,
    automatic=False,
    plan=False,
    overrides=None,
    session=None,
    target_prompts=None,
    geometry_overrides=None,
    fidelity="agent",
    whole_rigid=(),
    target_key=None,
    inventory=None,
    selectors=(),
    collision_only=False,
):
    source = Path(source).resolve()
    sha = digest(source)
    input_hash = signature([sha, session]) if session is not None else sha
    output = choose_output(source, output.resolve(), automatic, input_hash)
    if not plan:
        output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".run.lock"
    lock_context = (
        nullcontext()
        if plan and not lock_path.exists()
        else lock_path.open("r" if plan else "a")
    )
    with lock_context as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_SH if plan else fcntl.LOCK_EX)
        stages = Stages(output, source, input_hash, plan)
        if session is not None:
            stages.data.update(archive_sha256=sha, recording_session=session)
        try:
            delivery = execute(
                source,
                output,
                stages,
                sha,
                overrides or {},
                session,
                target_prompts,
                geometry_overrides,
                fidelity, whole_rigid, target_key, inventory, selectors, collision_only,
            )
        except Exception as exc:
            stages.data.update(
                status="needs_review" if isinstance(exc, NeedsReview) else "failed",
                error=str(exc),
            )
            stages.save()
            raise
        if plan:
            print(
                json.dumps(
                    {
                        "input": str(source),
                        "output": str(output),
                        "stages": stages.decisions,
                    },
                    indent=2,
                )
            )
        else:
            stages.data.update(status=delivery["status"])
            stages.data.pop("error", None)
            stages.data.pop("legacy_rebuilt", None)
            stages.data["last_run"] = stages.decisions
            stages.save()
            for row in stages.decisions:
                print(row["action"], row["stage"], "-", row["reason"])
            print(output / "delivery.json", flush=True)
            if "archive" in delivery:
                print(output / delivery["archive"], flush=True)


def execute(
    source,
    output,
    cache,
    sha,
    overrides,
    session=None,
    target_prompts=None,
    geometry_overrides=None,
    fidelity="agent",
    whole_rigid=(),
    target_key=None,
    inventory=None,
    selectors=(),
    collision_only=False,
):
    from calibrated_recording import sample_episode
    from raw_asset_review import review_pair

    env = runtime_environment(ROOT / "checkpoints/sam3d-runtime")

    env.setdefault("USDCRAFT_OUTPUT_ROOT", str(output))

    def worker(runtime, script, *args):
        subprocess.run(
            [
                env.get(runtime, sys.executable),
                str(ROOT / "scripts" / script),
                *map(str, args),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )

    reviewed = read(target_prompts) if target_prompts else {}
    revisions = geometry_overrides or {}
    profiles = [
        revision for revision in revisions.values()
        if isinstance(revision, dict) and revision.get("operator") == "registered_radial_profile"
        and revision.get("source_sha256") == sha
    ]
    extra_frames = sorted(
        {
            view["frame"]
            for target in reviewed.get("targets", [])
            for view in target.get("observations", [])
            if type(view.get("frame")) is int
        }
        | {row["frame"] for revision in profiles for row in revision.get("observations", []) if type(row.get("frame")) is int}
    )
    frames = output / "recording.json"
    calibrated = source.suffix.lower() != ".zip"
    additional_cameras = tuple(reviewed.get("additional_cameras", ())) if calibrated else ()
    calibration_frames = reviewed.get("calibration_frames", []) if calibrated else []
    reference_frames = sorted(
        {
            view["reference_frame"]
            for target in reviewed.get("targets", [])
            for view in target.get("observations", [])
            if type(view.get("reference_frame")) is int
        }
    ) if calibrated else []

    reference_inventory = read(inventory) if inventory else {}
    if reference_inventory:
        if reference_inventory.get("source_sha256") != sha or reference_inventory.get("target_key") != target_key:
            raise ValueError("The supplied observations do not match this recording and target")
        refs = [reference_inventory["rest"], *reference_inventory.get("interior_frames", [])]
        for part in reference_inventory.get("parts", []):
            refs.extend(o["ref"] for o in part.get("states", []) + part.get("lines", []))
        reference_frames = sorted(set(reference_frames) | set(refs))

    def record():
        if calibrated:
            episode = output / "inspect"
            worker("DATA_PYTHON", "inspect_episode.py", source, "--output", episode)
            audit = read(episode / "audit.json")
            count = audit["streams"][audit["synchronization"]["reference"]][
                "decoded_frames"
            ]
            worker(
                "DATA_PYTHON",
                "check_camera_frames.py",
                episode,
                "--frames",
                *(calibration_frames or [max(1, round(0.02 * count)), max(2, round(0.21 * count))]),
                *(["--additional-cameras", *additional_cameras] if additional_cameras else []),
            )
            result = sample_episode(
                episode, output / "frames", source, additional_cameras, [i for i in reference_frames if 0 <= i < count]
            )
        else:
            result = sample(source, output / "frames", session, extra_frames)
        write_json(frames, result)

    recording_code = (
        code(
            "inspect_episode",
            "check_camera_frames",
            "articulation_views",
            "calibrated_recording",
        )
        if calibrated
        else code("raw_recording")
    )
    calibration_key = []
    if not calibrated:
        with ZipFile(source) as archive:
            meta, _ = metadata(archive, session)
        extra_frames = [i for i in extra_frames if 0 <= i < meta["frame_count"]]
        calibration_key = [
            calibration(camera, source) for camera in meta.get("cameras", [meta])
        ]
    rec_patterns = ["recording.json", "frames"] + (["inspect"] if calibrated else [])
    cache.stage(
        "recording",
        [sha, recording_code, calibration_key, session, extra_frames, additional_cameras, reference_frames, calibration_frames],
        [],
        rec_patterns,
        record,
        adopt=lambda: raw_legacy.recording_matches(source, output, sha),
    )
    target_path = output / "targets.json"
    target_label = None
    if target_key:
        from tracking_spec import semantic_targets
        target_label = dict(semantic_targets(source, target_key)[0])
        if reference_inventory:
            target_label["preferred_rest_frame"] = reference_inventory["rest"]
    if not target_prompts:
        from target_observations import propose
        selection = output / "target-selection"
        def select_targets():
            result = propose(read(frames)["frames"], selection, target_label)
            write_json(selection / "prompts.json", result)
        cache.stage("target_selection", [code("target_observations", "observe_articulation", "export_fidelity"), target_label],
                    ["recording"], ["target-selection"], select_targets)
        target_prompts = selection / "prompts.json"


    from target_observations import select_instances
    selected = output / "selected-prompts.json"
    selection_deps = [] if reviewed else ["target_selection"]
    def select():
        spec = read(target_prompts)
        items = select_instances(spec["targets"], selectors)
        if not items:
            raise ValueError("Empty target inventory")
        write_json(selected, {**spec, "targets": items})
    cache.stage("selected_prompts", [reviewed, selectors, code("target_observations")],
                selection_deps, [selected.name], select)
    if cache.plan and (not selected.is_file() or "selected_prompts" in cache.pending):
        object_stages = ["segmentation", "conditions", "decision", "sam3d", "geometry",
                         "refinement", "structure", "collision"]
        if collision_only:
            object_stages.append("collision_delivery")
        else:
            object_stages.extend(["physics_config", "usdcraft", "physics", "preview", "fidelity", "interaction"])
        for stage in [*object_stages, "object/package", "package"]:
            cache.decisions.append(
                {
                    "stage": stage,
                    "action": "run",
                    "reason": "objects determined by discovery",
                }
            )
        return
    spec = read(selected)
    targets = spec["targets"]
    names = [t["name"] for t in targets]
    target_rows = {t["name"]: dict(name=t["name"], label=t["label"], role=t.get("role"), views=[])
                   for t in targets}
    if not cache.plan:
        write_json(target_path, list(target_rows.values()))
    if set(overrides) - set(names):
        raise ValueError(
            f"Unknown object in physics overrides; expected one of {names}"
        )
    if set(revisions) - set(names):
        raise ValueError(
            f"Unknown object in geometry overrides; expected one of {names}"
        )
    def validate_revision(name, revision):
        if calibrated:
            if not isinstance(revision, dict) or revision.get("operator") not in {
                "revolved_profile", "plate_assembly", "lattice_wall",
            }:
                raise ValueError(f"Invalid reviewed metric geometry operator for {name}")
            return
        if isinstance(revision, dict) and revision.get("operator") == "registered_radial_profile":
            if revision.get("source_sha256") != sha:
                raise ValueError("Registered profile evidence belongs to a different recording")
            return
        dimensions = (
            revision.get("dimensions_m") if isinstance(revision, dict) else None
        )
        if (
            not isinstance(dimensions, list)
            or len(dimensions) != 3
            or all(v is None for v in dimensions)
            or any(
                v is not None
                and (type(v) not in (float, int) or not np.isfinite(v) or v <= 0)
                for v in dimensions
            )
        ):
            raise ValueError(
                f"Invalid geometry override for {name}: use three positive Z-up extents or null"
            )
    unknown = set(whole_rigid) - set(names) - {"all"}
    if unknown:
        raise ValueError(f"Unknown whole-rigid targets {sorted(unknown)}; detected {names}")
    cache.data["objects"] = names
    rigid_prompts = {f"object-{index:02d}" for index, item in enumerate(reviewed.get("targets", []), 1)
                     if item.get("mode") == "rigid"}
    def process(prompt):
        name = prompt["name"]
        label = f"{name}/segmentation"
        report = output / label / "targets.json"
        def segment():
            worker("DATA_PYTHON", "raw_targets.py", frames, selected, name)
            item, = read(report)
            if item.get("error"):
                raise NeedsReview(item["error"])
        try:
            cache.stage(label, [prompt, spec.get("support_camera"), code("raw_targets", "calibrated_targets", "raw_views"),
                                checkpoint_files([ROOT / "checkpoints/sam2.1_hiera_large.pt"])],
                        ["recording"], [label, f"{name}/*-mask.png"], segment)
        except Exception as exc:
            target_rows[name]["error"] = str(exc)
            write_json(target_path, list(target_rows.values()))
            raise
        target = read(report)[0] if report.is_file() else target_rows[name]
        target_rows[name] = target
        if not cache.plan:
            write_json(target_path, list(target_rows.values()))
        if name in revisions:
            validate_revision(name, revisions[name])
        process_object(target, output, cache, calibrated, worker, overrides, revisions.get(name),
                       fidelity, forced="all" in whole_rigid or name in whole_rigid or name in rigid_prompts,
                       collision_only=collision_only)

    def scene(ready):
        targets = [target_rows[t["name"]] for t in ready]
        names = [t["name"] for t in targets]
        def overview():
            panels = [cv2.imread(str(output / name / "segmentation/targets.jpg"))[:, :640] for name in names]
            if len(panels) % 2:
                panels.append(np.zeros_like(panels[0]))
            if not cv2.imwrite(str(output / "targets.jpg"), np.vstack([np.hstack(panels[i:i+2])
                                                                       for i in range(0, len(panels), 2)])):
                raise OSError("Could not write target overview")
        cache.stage("targets_overview", names, [n + "/segmentation" for n in names], ["targets.jpg"], overview)
        deliveries = [n + "/physics" for n in names]
        extras = []
        all_rigid = all((output / n / "decision/decision.json").exists() and
                        read(output / n / "decision/decision.json")["mode"] == "rigid" for n in names)
        receivers = [t for t in targets if (output / t["name"] / "perforations.json").exists()]
        transfers = [t for t in targets if t.get("role") == "transferred"]
        pair = (all_rigid and len(receivers) == len(transfers) == 1 and receivers[0] != transfers[0]
                and (output / transfers[0]["name"] / "metric/fit.json").is_file()
                and bool(read(output / transfers[0]["name"] / "metric/fit.json").get("slender_fit")))
        if pair:
            extras = [
                output / f
                for f in [
                    "insertion.xml",
                    "insertion-validation.json",
                    "collision-section.png",
                    "release-validation.json",
                ]
            ]
            cache.stage(
                "interaction",
                code("raw_asset_review"),
                deliveries,
                [p.name for p in extras],
                lambda: review_pair(output, targets),
            )
        elif (
            cache.plan
            and any(t.get("role") == "transferred" for t in targets)
            and any(n + "/geometry" in cache.pending for n in names)
        ):
            cache.decisions.append(
                {
                    "stage": "interaction",
                    "action": "conditional",
                    "reason": "depends on detected openings",
                }
            )
        return [output / "targets.jpg", *extras], ["targets_overview"] + (["interaction"] if pair else [])
    return deliver_batch(output, cache, targets, process, fidelity,
                         None if collision_only else scene, collision_only=collision_only)


def process_object(
    target, output, cache, calibrated, worker, overrides, revision=None, fidelity="agent",
    *, forced=False, collision_only=False,
):
    from calibrated_geometry import prepare_hull
    from agent_asset_plan import observe_instance

    name = target["name"]
    folder = output / name
    rows = [dict(r) for r in target["views"]]
    config = folder / "conditions.json"

    stage = cache.object_stage(name)

    target = {**target, "views": rows}

    def conditions():
        if calibrated:
            prepare_hull(target, folder)
        else:
            prepare_views(rows, folder)
        write_json(
            config,
            {
                "object": name,
                "views": rows,
                "anchor": rows[0]["id"],
                "same_object_state": True,
                "depth_source": "calibrated silhouette hull"
                if calibrated
                else "aligned RGB-D",
                "verification_views": target.get("verification_views", []),
                "output": str(folder / "sam3d"),
                "seeds": [42],
                "quality": {
                    "texture_size": 1024,
                    "simplify": 0.95,
                    "fill_holes": False,
                },
            },
        )

    def condition_valid():
        return raw_legacy.conditions_match(
            folder, target, prepare_hull if calibrated else None, prepare_views
        )

    referenced = {
        row[k]
        for row in rows + target.get("verification_views", [])
        for k in ("rgb", "depth", "mask", "final_rgb")
        if row.get(k)
    }
    observations = {
        path: digest(path) if Path(path).exists() else None
        for path in sorted(referenced)
    }
    stage(
        "conditions",
        [
            target,
            observations,
            inspect.getsource(conditions),
            inspect.getsource(prepare_hull if calibrated else prepare_views),
        ],
        ([name + "/segmentation"] if name + "/segmentation" in cache.pending else []),
        [
            "conditions.json",
            "*-condition.npy",
            "*-silhouette-depth.npy",
            "hull.npz",
        ],
        conditions,
        adopt=condition_valid,
    )
    # Conditions may synthesize depth paths; routing uses the immutable recording rows.
    target = {**target, "views": read(config)["views"]} if not cache.plan else target
    stage("decision", [code("agent_asset_plan", "observe_articulation", "export_fidelity"), forced, target],
          ["recording", name + "/conditions"], ["decision"],
          lambda: observe_instance(folder / "decision", target, read(output / "recording.json")["frames"], forced))
    if not cache.plan:
        decision = read(folder / "decision/decision.json")
        if decision["mode"] == "needs_review":
            raise NeedsReview(f"Unresolved interaction for {name}; see {folder / 'decision/decision.json'}")
    stage(
        "sam3d",
        [
            code(
                "run_sam3d_multiview",
                "sam3d_common",
                "multiview_inputs",
                "multiview_fusion",
                "projected_pointmaps",
                "sam3d_quality",
            ),
            checkpoint_files(DEFAULT_WEIGHTS.glob("*")),
        ],
        [name + "/conditions"],
        ["sam3d"],
        lambda: worker(
            "MESH_PYTHON", "run_sam3d_multiview.py", config, "--mode", "consensus"
        ),
        adopt=lambda: raw_legacy.sam_matches(folder),
    )
    def metric():
        if revision and revision.get("operator") == "registered_radial_profile":
            worker("MUJOCO_PYTHON", "registered_profile.py", config, json.dumps(revision))
        elif revision and not calibrated:
            worker("MUJOCO_PYTHON", "raw_geometry_revision.py", config, json.dumps(revision))
        else:
            worker("MUJOCO_PYTHON", "raw_metric_asset.py", config, *([json.dumps(revision)] if revision else ["--preserve-source"]))
    stage("geometry", [code("raw_metric_asset", "calibrated_geometry", "perforated_geometry", "photo_bake",
                            "axial_geometry", "reviewed_metric_geometry", "raw_geometry_revision",
                            "registered_profile", "bake_asset_photos", "hybrid_surface"), revision,
                       {str(p): digest(p) for row in (revision or {}).get("observations", [])
                        for k in ("mask", "unknown_mask") if row.get(k) for p in [ROOT / row[k]]}],
          [name + "/sam3d", name + "/conditions"], ["metric", "functional-collision", "perforations.json"], metric)
    finish_instance(folder, target, stage, worker, overrides.get(name, {}), fidelity, collision_only)


def finish_instance(folder, target, stage, worker, params, fidelity, collision_only=False):
    from agent_asset_plan import compile_instance, refine
    from export_fidelity import run as export_review
    from fidelity_review import evidence_check
    from raw_asset_review import review_object

    name = target["name"]
    def dep(label):
        return name + "/" + label
    geometry = folder / "refinement"
    stage("refinement", [code("agent_asset_plan", "export_fidelity", "observe_articulation"), target],
          [dep("geometry")], ["refinement"], lambda: refine(folder / "metric", target, geometry))
    def structure():
        cells = folder / "functional-collision"
        compile_instance(geometry / "visual.glb", folder / "decision/decision.json", target,
                         folder / "structure", cells, folder / "metric/visual.glb")
    stage("structure", code("agent_asset_plan", "structure_operator_dispatch", "caster_assembly",
                            "threaded_structure_pipeline", "thread_interface_compiler", "geometry_feature_compiler", "rigid_physics_plan"),
          [dep("decision"), dep("refinement"), dep("geometry")], ["structure"], structure)
    config = folder / "physics.usdcraft.json"
    plan = folder / "structure/structure_plan.json"
    interaction = folder / "physics-interaction"
    stage("collision", code("adaptive_collision", "compile_collision", "compile_interaction", "interaction_contract",
                            "validate_mujoco_interaction", "textured_mjcf", "validate_cavity_access"),
          [dep("structure")], ["physics-interaction"],
          lambda: worker("MUJOCO_PYTHON", "compile_interaction.py", plan, "--output", interaction))
    if collision_only:
        from collision_delivery import export_asset

        def export_collision():
            metadata = (geometry / "fit.json", geometry / "surface_result.json",
                        folder / "decision/decision.json", folder / "structure/operator_dispatch.json",
                        folder / "perforations.json")
            export_asset(plan, interaction, folder / "collision-asset", metadata)

        stage("collision_delivery", code("collision_delivery"), [dep("collision"), dep("refinement")],
              ["collision-asset"], export_collision)
        return

    from usdcraft_delivery import deliver

    if not isinstance(params, dict) or any(
        k not in {"static_friction", "dynamic_friction", "restitution", "density_kg_m3", "shell_thickness_m"}
        or type(v) not in (float, int) or not np.isfinite(v) or v < 0
        or (k in {"density_kg_m3", "shell_thickness_m"} and v == 0)
        or (k == "restitution" and v > 1) for k, v in params.items()
    ):
        raise ValueError(f"Invalid material parameters for {name}")
    def configure():
        evidence = ["Require estimated dry sliding friction for each contact material and document its rationale."]
        if params:
            evidence.append("User-specified physical values in SI: " + json.dumps(params))
        worker("MUJOCO_PYTHON", "make_usdcraft_physics_config.py", plan, "--image", geometry / "fit-photos.jpg",
               "--output", config, "--run-output", folder / "physics", "--interaction-manifest",
               interaction / "manifest.json", "--backend", "codex", "--label", name,
               *(arg for value in evidence for arg in ("--evidence", value)))
    runtime = [os.environ.get(key) for key in ("USDCRAFT_CODEX_MODEL", "USDCRAFT_CODEX_REASONING")]
    stage("physics_config", [code("make_usdcraft_physics_config"), params, runtime], [dep("collision"), dep("refinement")],
          [config.name], configure)
    stage("usdcraft", code("run_usdcraft", "validate_physics", "bind_collision_assets", "link_alignment"),
          [dep("physics_config")], ["physics"],
          lambda: worker("MUJOCO_PYTHON", "run_usdcraft.py", config, "--direct", "--max-repairs", "0"))
    def package_physics():
        record_id = deliver(folder, params)
        write_json(folder / "physics.pipeline.json", dict(status="physics_validated", backend="codex", record_id=record_id,
                   structure_plan=str(plan), manifest=str(folder / "physics/manifest.json"), config=str(config)))
    stage("physics", code("usdcraft_delivery", "link_alignment", "raw_rigid_delivery"),
          [dep("usdcraft"), dep("refinement"), dep("structure")],
          ["physics.pipeline.json", "asset/usdcraft", "asset/collision", "asset/visual.*", "asset/fit.json",
           "asset/model.*", "asset/physics.json", "asset/validation.json", "asset/decision.json",
           "asset/surface_result.json", "asset/perforations.json", "asset/operator_dispatch.json"],
          package_physics, clean=[name + "/physics.pipeline.json", name + "/asset"])
    def preview():
        review_object(folder.parent, target)
        worker("MESH_PYTHON", "render_operator_previews.py", "--structure-plan", plan,
               "--collision-dir", interaction / "collision", "--output", folder / "asset/collision-wireframe.png")

    stage("preview", code("raw_asset_review", "render_operator_previews"), [dep("physics"), dep("collision")],
          ["asset/orthographic.jpg", "asset/collision-wireframe.png", "asset/selected-views.json"], preview)
    def verify():
        rows = target.get("verification_views") or target["views"]
        fit = read(geometry / "fit.json")
        checks = evidence_check(fit)
        if fit.get("revision_silhouettes"):
            scores = [r["after"] for r in fit["revision_silhouettes"]]
            checks[0].update(iou=scores, passed=min(scores) >= checks[0]["minimum_iou"])
        if fidelity == "agent" and not fit.get("geometry_verification"):
            checks = [c for c in checks if c["name"] == "independent_silhouette" and c["iou"]]
        checks.append({"name": "photographic_surface_review",
                       "passed": read(geometry / "surface_result.json")["status"] == "passed"})
        export_review(folder / "asset/visual.glb", [(r["rgb"], r["mask"]) for r in rows],
                      folder / "export-review", fidelity, checks)
        shutil.copyfile(folder / "export-review/fidelity.json", folder / "asset/fidelity.json")
    if fidelity:
        stage("fidelity", [code("fidelity_review", "export_fidelity"), fidelity],
              [dep("preview")], ["export-review", "asset/fidelity.json"], verify)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", action="append", default=[])
    parser.add_argument("--inventory", type=Path, help="Optional frame evidence for a selected instance")
    parser.add_argument("--target-key", help="HDF5 metadata field:index for single-instance recipes")
    parser.add_argument("--whole-rigid", action="append", default=[], nargs="?", const="all", metavar="OBJECT")
    parser.add_argument("--auto-output", action="store_true")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--physics-overrides", type=Path)
    parser.add_argument("--collision-only", action="store_true")
    parser.add_argument("--session")
    parser.add_argument("--target-prompts", type=Path)
    parser.add_argument("--geometry-overrides", type=Path)
    parser.add_argument("--fidelity-review", choices=("evidence", "agent"), default="agent")
    args = parser.parse_args()
    run(
        args.source,
        args.output,
        args.auto_output,
        args.plan,
        read(args.physics_overrides) if args.physics_overrides else {},
        args.session,
        args.target_prompts,
        read(args.geometry_overrides) if args.geometry_overrides else None,
        args.fidelity_review, args.whole_rigid, args.target_key, args.inventory, args.target, args.collision_only,
    )
