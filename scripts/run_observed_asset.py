"""Run and resume calibrated observation-driven reconstruction for one selected instance."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from codex_worker import require_codex_backend


from sam3d_common import digest
from tracking_spec import semantic_targets, write_json

ROOT = Path(__file__).resolve().parents[1]


def runtime_environment(runtime):
    env = dict(os.environ)
    if runtime.is_dir():
        cuda = runtime / "cuda121"
        env.setdefault("CUDA_HOME", str(cuda))
        env.setdefault("CC", str(cuda / "bin/x86_64-conda-linux-gnu-cc"))
        env.setdefault("CXX", str(cuda / "bin/x86_64-conda-linux-gnu-c++"))
        env.setdefault("CUDAHOSTCXX", env["CXX"])
        env.setdefault("TORCH_HOME", str(runtime / "torch-hub"))
        env["PATH"] = str(cuda / "bin") + os.pathsep + env["PATH"]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [
                str(cuda / "lib"),
                str(runtime / "render-gl/lib"),
                env.get("LD_LIBRARY_PATH", ""),
            ]
        )
    return env


def run(recipe_path, output, fidelity="agent", collision_only=False):
    recipe = json.loads(recipe_path.read_text())
    require_codex_backend(recipe.get("physics", {}).get("backend", "codex"))
    base = recipe_path.parent
    source = (base / recipe["source_hdf5"]).resolve()
    target = semantic_targets(source, recipe["target_key"])[0]
    evidence = recipe["structure"].get("observations")
    physics = recipe.get("physics", {})
    supplied = (base / evidence).resolve() if evidence else None
    source_sha = digest(source)
    fingerprint = hashlib.sha256(
        json.dumps(
            [recipe, source_sha, digest(supplied) if supplied else None], sort_keys=True
        ).encode()
    ).hexdigest()
    manifest_path = output / "pipeline_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("input_sha256") != fingerprint:
            raise ValueError(
                "Output belongs to different inputs. Choose another output for the new recipe."
            )
    elif any(p.name != ".run.lock" for p in output.iterdir()):
        raise FileExistsError(f"Cannot adopt existing artifacts in {output}")
    else:
        manifest = dict(
            schema_version=1,
            source_hdf5=str(source),
            target=target,
            input_sha256=fingerprint,
            stages={},
        )
    env = runtime_environment(
        (
            base
            / recipe.get("sam3d", {}).get("runtime", ROOT / "checkpoints/sam3d-runtime")
        ).resolve()
    )
    data, mesh = env["DATA_PYTHON"], env["MESH_PYTHON"]
    physics_py = env["MUJOCO_PYTHON"]

    def command(python, script, *args):
        subprocess.run(
            [python, str(ROOT / "scripts" / script), *map(str, args)],
            env=env,
            cwd=ROOT,
            check=True,
        )

    invalidated = False

    def stage(name, directories, action, artifacts, *, options=None):
        nonlocal invalidated
        dependencies = {
            "structure": [
                "compile_observed_structure",
                "articulation_geometry",
                "observed_photo",
                "photo_views",
                "photo_bake",
                "interior_reconstruction",
                "articulation_fit",
            ],
            "review": ["review_interior_asset"],
            "fidelity": [
                "structured_fidelity",
                "fidelity_review",
                "observe_articulation",
                "observed_photo",
                "photo_bake",
                "review_interior_asset",
            ],
            "collision_delivery": [
                "run_physics_pipeline", "compile_interaction", "compile_collision",
                "adaptive_collision", "validate_mujoco_interaction", "collision_delivery", "asset_delivery",
            ],
            "physics_handoff": [
                "interaction_contract",
                "validate_mujoco_interaction",
                "textured_mjcf",
                "validate_cavity_access",
                "make_usdcraft_physics_config",
                "compile_collision",
                "run_usdcraft",
                "validate_hinges",
            ],
        }
        implementation = {
            s: digest(ROOT / "scripts" / (s + ".py"))
            for s in dependencies.get(name, [])
        }
        if options is not None:
            implementation["options"] = options
        prev = manifest["stages"].get(name, {})
        if (
            not invalidated
            and prev.get("implementation", {}) == implementation
            and prev.get("status") == "passed"
            and prev.get("artifacts")
            and all(
                (output / p).is_file() and digest(output / p) == sha
                for p, sha in prev["artifacts"].items()
            )
        ):
            print(f"reuse {name}", flush=True)
            return
        print(f"run {name}", flush=True)
        invalidated = True
        manifest["status"] = "running"
        manifest["stages"][name] = {"status": "running"}
        write_json(manifest_path, manifest)
        for path in directories:
            if path.exists():
                archive = (
                    output
                    / ".previous"
                    / str(time.time_ns())
                    / path.relative_to(output)
                )
                archive.parent.mkdir(parents=True, exist_ok=True)
                path.rename(archive)
        try:
            action()
            paths = artifacts()
            if not paths or not all(p.is_file() for p in paths):
                raise ValueError(f"Missing expected output from {name}")
            manifest["stages"][name] = dict(
                status="passed",
                implementation=implementation,
                artifacts={str(p.relative_to(output)): digest(p) for p in paths},
            )
        except Exception as exc:
            report = output / "fidelity/fidelity.json"
            status = (
                "needs_review"
                if name == "fidelity"
                and report.is_file()
                and json.loads(report.read_text())["status"] == "needs_review"
                else "failed"
            )
            manifest["status"] = status
            manifest["stages"][name] = dict(status=status, error=str(exc))
            raise
        finally:
            write_json(manifest_path, manifest)

    episode = output / "inspect"
    cross = episode / "cross_camera_calibration"
    stage(
        "inspect",
        [episode],
        lambda: command(data, "inspect_episode.py", source, "--output", episode),
        lambda: [
            episode / "audit.json",
            episode / "calibration.json",
            *sorted((episode / "timestamps").glob("*.csv")),
            *sorted((episode / "videos").glob("*")),
        ],
    )
    stage(
        "calibrate",
        [cross],
        lambda: command(
            data, "check_camera_frames.py", episode, "--frames", "45", "90"
        ),
        lambda: [
            cross / "transform_convention_check.json",
            cross / "camera_to_RGBD0.json",
        ],
    )
    observed = output / "observations"

    def observation():
        from observe_structure_candidates import observe

        observed.mkdir()
        inventory = (
            json.loads(supplied.read_text())
            if supplied
            else observe(episode, target, observed)
        )
        if (
            inventory["source_sha256"] != source_sha
            or inventory["target_key"] != target["target_key"]
        ):
            raise ValueError("Observation metadata refers to another source or target")
        write_json(observed / "observations.json", inventory)

    stage("observe", [observed], observation, lambda: [observed / "observations.json"])
    inventory = json.loads((observed / "observations.json").read_text())
    cond = output / "conditions"
    cfg = cond / "conditions.json"

    def conditions():
        from articulation_conditions import prepare

        prepare(episode, inventory, cond)
        command(data, "articulation_conditions.py", cfg)

    stage(
        "sam2",
        [cond],
        conditions,
        lambda: sorted(f for f in cond.rglob("*") if f.is_file()),
    )
    generated = output / "sam3d"
    source_mesh = generated / "consensus-seed42/mesh.glb"
    stage(
        "sam3d",
        [generated],
        lambda: command(mesh, "run_sam3d_multiview.py", cfg),
        lambda: [
            source_mesh,
            generated / "manifest.json",
            generated / "consensus-seed42/quality_gate.json",
        ],
    )
    structure = output / "structure"

    def build():
        from compile_observed_structure import compile_asset

        compile_asset(episode, inventory, source_mesh, structure)

    stage(
        "structure",
        [structure],
        build,
        lambda: sorted(f for f in structure.rglob("*") if f.is_file()),
    )
    plan = structure / "structure_plan.json"
    cfg = json.loads((cond / "conditions.json").read_text())
    interaction, physics_dir = output / "interaction", output / "physics"
    if collision_only:
        interaction = output / "collision-only-interaction"
        archive = output / "asset.zip"
        report = output / "collision-only.pipeline.json"
        mode = physics.get("collision_mode", "adaptive")
        stage("collision_delivery", [interaction, report, archive],
              lambda: command(physics_py, "run_physics_pipeline.py", plan,
                              "--image", cfg["views"][0]["rgb"],
                              "--output", output / "collision-only", "--interaction-output", interaction,
                              "--mujoco-python", physics_py, "--collision-mode", mode,
                              "--collision-only", "--archive", archive),
              lambda: [report, archive], options={"collision_mode": mode})
        manifest.update(status="complete", physics_estimation="skipped", archive=archive.name)
        write_json(manifest_path, manifest)
        print(archive)
        return

    args = [
        plan,
        "--image",
        cfg["views"][0]["rgb"],
        "--output",
        physics_dir,
        "--interaction-output",
        interaction,
        "--mujoco-python",
        physics_py,
        "--backend",
        physics.get("backend", "codex"),
    ]
    args.append("--execute-estimation")
    args.extend(["--collision-mode", physics.get("collision_mode", "adaptive")])
    if physics.get("prepare_only", False):
        args.append("--prepare-only")
    stage(
        "physics_handoff",
        [
            interaction,
            physics_dir,
            output / "physics.usdcraft.json",
            output / "physics.pipeline.json",
        ],
        lambda: command(physics_py, "run_physics_pipeline.py", *args),
        lambda: [
            output / "physics.pipeline.json",
            output / "physics.usdcraft.json",
            *sorted(p for p in interaction.rglob("*") if p.is_file()),
            *sorted(p for p in physics_dir.rglob("*") if p.is_file()),
        ],
    )
    if any(
        "opening_asset_m" in record
        for record in json.loads((structure / "interior_evidence.json").read_text())
    ):
        review = output / "review"
        stage(
            "review",
            [review],
            lambda: command(physics_py, "review_interior_asset.py", output),
            lambda: [
                review / "asset.zip",
                review / "comparison.png",
                *sorted(review.rglob("*-*.png")),
            ],
        )
    stage(
        "fidelity",
        [],
        lambda: command(physics_py, "structured_fidelity.py", output, fidelity),
        lambda: [
            output / "fidelity/fidelity.json",
            *sorted((output / "fidelity").glob("asset.zip")),
        ],
        options={
            "mode": fidelity,
            "inputs": {
                name: manifest["stages"][name]["artifacts"]
                for name in ("structure", "physics_handoff", "review")
                if name in manifest["stages"]
            },
        },
    )
    manifest.pop("physics_estimation", None)
    manifest.pop("archive", None)
    manifest["status"] = json.loads((output / "physics.pipeline.json").read_text())[
        "status"
    ]
    write_json(manifest_path, manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("recipe", type=Path)
    p.add_argument("--collision-only", action="store_true")
    p.add_argument("--fidelity-review", choices=("agent", "evidence"), default="agent")
    args = p.parse_args()
    path = args.recipe.resolve()
    output = (path.parent / json.loads(path.read_text())["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(path, output, args.fidelity_review, args.collision_only)
