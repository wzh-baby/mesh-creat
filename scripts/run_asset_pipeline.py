#!/usr/bin/env python3
"""Run the canonical asset-to-physics pipeline.

The recipe owns orchestration only.  SAM2, SAM3D, structure operators,
collision/MuJoCo validation, and USDCraft keep their existing implementations.
Each stage receives the previous stage's manifest or resolved asset path.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from codex_worker import require_codex_backend


ROOT = Path(__file__).resolve().parents[1]


def _runtime_python(name: str) -> str:
    """Use the runtime selected by ``pipeline.py`` when one is provided."""
    return os.environ.get(name, sys.executable)


def _resolve(base: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _replace(value, tokens):
    if isinstance(value, str):
        result = value
        for key, replacement in tokens.items():
            result = result.replace(key, str(replacement))
        return result
    if isinstance(value, list):
        return [_replace(item, tokens) for item in value]
    if isinstance(value, dict):
        return {key: _replace(item, tokens) for key, item in value.items()}
    return value


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _run(command, *, env):
    completed = subprocess.run(command, cwd=ROOT, env=env)
    if completed.returncode:
        raise RuntimeError(f"Stage failed with exit code {completed.returncode}: {' '.join(map(str, command))}")


def _sam3d_mesh(output: Path) -> Path:
    preferred = output / "consensus-seed42" / "mesh.glb"
    if preferred.is_file():
        return preferred
    candidates = sorted(output.rglob("mesh.glb"))
    if not candidates:
        raise FileNotFoundError(f"SAM3D produced no mesh.glb under {output}")
    return candidates[0]


def _bind_sam3d_mesh(config: dict, mesh: Path) -> dict:
    """Bind the whole SAM3D result to whichever structure workflow is used.

    The canonical structure compiler consumes ``source_mesh``.  The two
    legacy parameterized wrappers consume ``whole_mesh``.  Keeping this
    compatibility at the orchestration boundary avoids a second pipeline or
    object-specific path rewrite.
    """
    encoded = json.dumps(config, ensure_ascii=False)
    if "${SAM3D_MESH}" not in encoded:
        return config
    value = str(mesh)
    if "source_mesh" in config:
        config["source_mesh"] = value
    if "whole_mesh" in config:
        config["whole_mesh"] = value
    return config


def _stage_config(config_path: Path, tokens: dict, destination: Path, output: Path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config = _replace(config, tokens)
    config = _normalise_paths(config, config_path.parent)
    config["output"] = str(output)
    _write_json(destination, config)


def _normalise_paths(value, base: Path, key: str | None = None):
    """Make known asset paths independent of the resolved recipe location."""
    path_keys = {
        "rgb", "mask", "unknown_mask", "weights", "source_mesh", "structure_mesh",
        "whole_mesh", "image", "checkpoint", "prompts", "source", "mask_path",
    }
    if isinstance(value, dict):
        return {name: _normalise_paths(item, base, name) for name, item in value.items()}
    if isinstance(value, list):
        return [_normalise_paths(item, base, key) for item in value]
    if key in path_keys and isinstance(value, str) and value and not value.startswith("${"):
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            return str((base / candidate).resolve())
    return value


def requests_collision_only(prompt):
    """Recognize an explicit request to omit estimated physics."""
    chinese = re.compile(
        r"^(?:(?:这次|本次|请|就|直接)\s*)*"
        r"(?:不需要|无需|不用|不要|跳过|不估计|不估算|不做)\s*(?:估计|估算|计算)?\s*物理属性"
    )
    english = re.compile(
        r"^(?:(?:please|for this run)\s+)*"
        r"(?:no|skip|omit|do not estimate|don't estimate)\s+(?:the\s+)?"
        r"(?:physics|physical (?:properties|parameters))\b",
        re.IGNORECASE,
    )
    clauses = re.split(r"[，。；！？,;.!?\n]", prompt or "")
    return any(chinese.match(clause.strip()) or english.match(clause.strip()) for clause in clauses)


def _recording_command(script, source, output, args, collision_only, *, targets, rigid):
    command = [_runtime_python("MUJOCO_PYTHON"), str(ROOT / "scripts" / script),
               str(source), str(output.resolve()), "--fidelity-review", args.fidelity_review]
    for flag, values in (("--target", targets), ("--whole-rigid", rigid)):
        for value in values:
            command.extend([flag, value])
    if collision_only:
        command.append("--collision-only")
    if args.plan:
        command.append("--plan")
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path, help="Pipeline recipe, calibrated HDF5, RealSense RGB-D ZIP or static-object orbit MP4")
    parser.add_argument("--target", action="append", default=[], metavar="ID_OR_LABEL",
                        help="Select an instance ID or object label; repeat for multiple targets (default: all)")
    parser.add_argument("--whole-rigid", action="append", nargs="?", const="all", default=[], metavar="OBJECT",
                        help="Reconstruct this detected object as one rigid body (omit ID for all)")
    parser.add_argument("--output", type=Path, help="Destination for a raw recording")
    parser.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES for SAM2/SAM3D")
    parser.add_argument("--prompt", help="Request text, e.g. 不需要物理属性")
    parser.add_argument("--no-physics", action="store_true",
                        help="Publish meshes and checked collisions without estimating physics")
    parser.add_argument("--plan", action="store_true", help="Print the resolved stage plan without running")
    parser.add_argument("--physics-overrides", type=Path, help="Per-object rigid material parameters in JSON")
    parser.add_argument("--video-config", type=Path, help="Reviewed monocular video prompts, scale and structure")
    parser.add_argument("--session", help="Recording directory inside a multi-session RealSense ZIP")
    parser.add_argument("--target-prompts", type=Path, help="Reviewed synchronized target observations in JSON")
    parser.add_argument("--geometry-overrides", type=Path, help="Reviewed per-object metric geometry")
    parser.add_argument("--fidelity-review", choices=("evidence", "agent"), default="agent",
                        help="Review the exported asset with an Agent (default) or numerical evidence only")
    args = parser.parse_args()

    recipe_path = args.recipe.resolve()
    suffix = recipe_path.suffix.lower()
    rgbd_suffixes = {".zip", ".hdf5", ".h5"}
    collision_only = args.no_physics or requests_collision_only(args.prompt)
    env = dict(os.environ)
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu

    if collision_only and args.physics_overrides:
        parser.error("Skipping physics conflicts with --physics-overrides")
    if args.session is not None and suffix != ".zip":
        parser.error("--session requires a RealSense ZIP input")
    if args.target_prompts is not None and suffix not in rgbd_suffixes:
        parser.error("--target-prompts requires a ZIP or HDF5 recording")
    if args.geometry_overrides is not None and suffix not in rgbd_suffixes:
        parser.error("--geometry-overrides requires a ZIP or HDF5 recording")
    if args.video_config is not None and suffix != ".mp4":
        parser.error("--video-config requires an MP4 input")

    if suffix in rgbd_suffixes or suffix == ".mp4":
        output = args.output or ROOT / "outputs" / "raw-assets" / recipe_path.stem
        script = "orbit_asset_pipeline.py" if suffix == ".mp4" else "raw_asset_pipeline.py"
        command = _recording_command(script, recipe_path, output, args, collision_only,
                                     targets=args.target, rigid=args.whole_rigid)
        if suffix in rgbd_suffixes and args.output is None:
            command.append("--auto-output")
        for flag, path in (("--target-prompts", args.target_prompts),
                           ("--geometry-overrides", args.geometry_overrides),
                           ("--physics-overrides", args.physics_overrides),
                           ("--video-config", args.video_config)):
            if path is not None:
                command.extend([flag, str(path.resolve())])
        if args.session is not None:
            command.extend(["--session", args.session])
        _run(command, env=env)
        return

    if suffix != ".json":
        parser.error("Expected a calibrated HDF5 recording, RealSense RGB-D ZIP, static-object orbit MP4 or JSON recipe")
    if args.physics_overrides:
        parser.error("--physics-overrides applies to raw recordings")
    if args.output:
        parser.error("--output applies to raw recording inputs; recipes specify output in JSON")
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if args.prompt is None:
        collision_only = collision_only or requests_collision_only(recipe.get("prompt"))
    require_codex_backend(recipe.get("physics", {}).get("backend", "codex"))
    if recipe.get("target_key") and args.whole_rigid and set(args.whole_rigid) - {"all", recipe.get("target_key", "object-01")}:
        parser.error("The requested whole-rigid object does not match the recipe target")
    base = recipe_path.parent
    output = _resolve(base, recipe["output"])
    structure = recipe.get("structure", {})
    if structure.get("workflow") == "reviewed_observations" and not (args.whole_rigid or recipe.get("physics", {}).get("rigid")):
        if args.target and set(args.target) != {recipe.get("target_key")}:
            parser.error("This reviewed recipe already selects a specific target; use its source recording to select other objects")
        if not structure.get("observations"):
            parser.error("reviewed_observations requires the calibrated part/state inventory")
        if args.plan:
            print(json.dumps({"target": recipe.get("target_key"), "workflow": "reviewed_observations",
                              "output": str(output), "collision_only": collision_only}, indent=2))
            return
        _run([_runtime_python("MUJOCO_PYTHON"), str(ROOT / "scripts/run_observed_asset.py"), str(recipe_path),
              "--fidelity-review", args.fidelity_review,
              *(["--collision-only"] if collision_only else [])], env=env)
        return
    auto = structure.get("workflow") == "auto" or not (
        structure.get("config") or recipe.get("sam3d", {}).get("config"))
    if auto or (args.whole_rigid and structure.get("observations")):
        # Keep historical manifests usable by their own runner. The new cache has a distinct schema.
        previous = output / "pipeline_manifest.json"
        if previous.is_file() and "input_sha256" in json.loads(previous.read_text()):
            output = output / "instances"
        rigid = args.whole_rigid
        if recipe.get("physics", {}).get("rigid") or (recipe.get("target_key") and rigid):
            rigid = ["all"]
        command = _recording_command("raw_asset_pipeline.py", _resolve(base, recipe["source_hdf5"]),
                                     output, args, collision_only,
                                     targets=args.target or recipe.get("targets", []), rigid=rigid)
        if recipe.get("target_key"):
            command.extend(["--target-key", recipe["target_key"]])
        if structure.get("observations"):
            command.extend(["--inventory", str(_resolve(base, structure["observations"]))])
        _run(command, env=env)
        return
    if args.target and set(args.target) != {recipe.get("target_key")}:
        parser.error("This explicit recipe selects its target through tracking prompts; pass the recording for target selection")
    _run_explicit_recipe(recipe_path, recipe, output, args, collision_only, env)


def _run_explicit_recipe(recipe_path, recipe, output, args, collision_only, env):
    base = recipe_path.parent
    if output.exists() and not args.plan:
        raise FileExistsError(f"Pipeline output already exists: {output}")
    source_hdf5 = _resolve(base, recipe["source_hdf5"])
    if not source_hdf5.is_file():
        raise FileNotFoundError(source_hdf5)

    inspect_cfg = recipe.get("inspect", {})
    tracking_cfg = recipe.get("sam2", recipe.get("tracking", {}))
    sam3d_cfg = recipe.get("sam3d", {})
    structure_cfg = recipe.get("structure", {})
    physics_cfg = recipe.get("physics", {})
    if not tracking_cfg.get("prompts"):
        raise ValueError("sam2.prompts is required because SAM2 needs reviewed seed points or masks")
    if not sam3d_cfg.get("config"):
        raise ValueError("sam3d.config is required")
    rigid = physics_cfg.get("rigid", False)
    if type(rigid) is not bool:
        raise ValueError("physics.rigid must be a boolean")
    if args.whole_rigid:
        rigid = True
        structure_cfg = {}
    if rigid and structure_cfg.get("config"):
        raise ValueError("Choose either physics.rigid or a structure.config")
    if not rigid and not structure_cfg.get("config"):
        raise ValueError("structure.config is required unless physics.rigid is true")

    inspect_output = _resolve(output, inspect_cfg.get("output", "inspect"))
    sam2_output = _resolve(output, tracking_cfg.get("output", "sam2"))
    sam3d_output = _resolve(output, sam3d_cfg.get("output", "sam3d"))
    structure_output = _resolve(output, structure_cfg.get("output", "structure"))
    interaction_output = _resolve(output, physics_cfg.get("interaction_output", "interaction"))
    physics_output = _resolve(output, physics_cfg.get("output", "physics"))
    tokens = {
        "${PIPELINE_OUTPUT}": output,
        "${SOURCE_HDF5}": source_hdf5,
        "${INSPECT_OUTPUT}": inspect_output,
        "${SAM2_OUTPUT}": sam2_output,
        "${SAM3D_OUTPUT}": sam3d_output,
        "${STRUCTURE_OUTPUT}": structure_output,
        "${INTERACTION_OUTPUT}": interaction_output,
        "${PHYSICS_OUTPUT}": physics_output,
    }
    if not args.plan:
        output.mkdir(parents=True, exist_ok=False)
    data_python = _runtime_python("DATA_PYTHON")
    mesh_python = _runtime_python("MESH_PYTHON")
    physics_python = _runtime_python("MUJOCO_PYTHON")
    inspect_command = [data_python, str(ROOT / "scripts/inspect_episode.py"), str(source_hdf5), "--output", str(inspect_output)]
    prompts = _resolve(base, _replace(tracking_cfg["prompts"], tokens))
    checkpoint_value = tracking_cfg.get("checkpoint")
    checkpoint_path = (
        _resolve(base, _replace(checkpoint_value, tokens))
        if checkpoint_value
        else ROOT / "checkpoints/sam2.1_hiera_large.pt"
    )
    model_config_value = tracking_cfg.get("model_config")
    model_config_path = (
        _resolve(base, _replace(model_config_value, tokens))
        if model_config_value
        else ROOT / "configs/sam2.1/sam2.1_hiera_l.yaml"
    )
    sam2_command = [
        data_python, str(ROOT / "scripts/run_sam2.py"),
        "--episode", str(inspect_output), "--prompts", str(prompts),
        "--output", str(sam2_output),
        "--checkpoint", str(checkpoint_path),
        "--config", str(model_config_path),
    ]
    if tracking_cfg.get("count") is not None:
        sam2_command.extend(["--count", str(tracking_cfg["count"])])
    if tracking_cfg.get("start") is not None:
        sam2_command.extend(["--start", str(tracking_cfg["start"])])
    if tracking_cfg.get("source"):
        sam2_command.extend(["--source", str(_resolve(base, tracking_cfg["source"]))])

    sam3d_config_path = _resolve(base, sam3d_cfg["config"])
    sam3d_resolved = output / "resolved" / "sam3d.json"
    if not args.plan:
        _stage_config(sam3d_config_path, tokens, sam3d_resolved, sam3d_output)
    sam3d_command = [
        mesh_python, str(ROOT / "scripts/run_sam3d_multiview.py"),
        str(sam3d_resolved), "--mode", sam3d_cfg.get("mode", "consensus"),
    ]
    if sam3d_cfg.get("fusion_stages"):
        sam3d_command.extend(["--fusion-stages", *sam3d_cfg["fusion_stages"]])

    # The structure recipe may refer to ${SAM3D_MESH}. Resolve that token after
    # SAM3D has completed, while keeping all relation/operator declarations in
    # one object-independent structure config.
    structure_command = None
    if not rigid:
        structure_config_path = _resolve(base, structure_cfg["config"])
        structure_resolved = output / "resolved" / "structure.json"
        structure_config = json.loads(structure_config_path.read_text(encoding="utf-8"))
        structure_config = _normalise_paths(_replace(structure_config, tokens), structure_config_path.parent)
        structure_config["output"] = str(structure_output)
        structure_workflow = structure_cfg.get("workflow", "structure_only")
        structure_scripts = {
            "structure_only": "structure_only.py",
            "whole_first": "run_whole_first_structural.py",
        }
        if structure_workflow not in structure_scripts:
            raise ValueError(f"Unsupported structure.workflow: {structure_workflow}")
        structure_command = [
            mesh_python, str(ROOT / "scripts" / structure_scripts[structure_workflow]),
            str(structure_resolved),
        ]

    physics_image_value = physics_cfg.get(
        "image", "${INSPECT_OUTPUT}/first_frames/RGB_Camera0.png"
    )
    physics_image = _resolve(base, _replace(physics_image_value, tokens))
    appearance_dir = output / "appearance"
    physics_command = [
        physics_python, str(ROOT / "scripts/run_physics_pipeline.py"),
        str(appearance_dir / "mesh.glb") if rigid else str(structure_output / "structure_plan.json"),
        "--image", str(physics_image),
        "--output", str(physics_output), "--interaction-output", str(interaction_output),
        "--backend", physics_cfg.get("backend", "codex"),
        "--mujoco-python", physics_python,
        "--steps", str(physics_cfg.get("steps", 1200)),
        "--collision-mode", physics_cfg.get("collision_mode", "adaptive"),
    ]
    stages = {"inspect": inspect_command, "sam2": sam2_command, "sam3d": sam3d_command}
    if collision_only:
        physics_command.extend(["--collision-only", "--archive", str(output / "asset.zip")])
    else:
        physics_command.append("--execute-estimation")
        if physics_cfg.get("prepare_only", False):
            physics_command.append("--prepare-only")
    if rigid:
        physics_command.extend(["--collision-reference", "${SAM3D_MESH}", "--rigid"])
        sam3d_settings = json.loads(sam3d_config_path.read_text(encoding="utf-8"))
        scale = physics_cfg.get("meters_per_unit", sam3d_settings.get("meters_per_unit"))
        if scale is not None:
            physics_command.extend(["--meters-per-unit", str(scale)])
    else:
        stages["structure"] = structure_command
    appearance_command = [physics_python, str(ROOT / "scripts/bake_asset_photos.py"),
                          "${SAM3D_MESH}" if rigid else str(structure_output / "structure_plan.json"),
                          str(sam3d_resolved), str(appearance_dir), "--inspect", str(inspect_output)]
    stages["appearance"] = appearance_command
    stages["collision_delivery" if collision_only else "physics"] = physics_command
    fidelity_dir = output / "fidelity"
    fidelity_command = [
        physics_python, str(ROOT / "scripts/export_fidelity.py"), "${EXPORTED_VISUAL}",
        str(sam3d_resolved), str(appearance_dir / "texture_manifest.json"),
        str(fidelity_dir), args.fidelity_review,
    ]
    if not collision_only:
        stages["fidelity"] = fidelity_command
    plan = {"source_hdf5": str(source_hdf5), "stages": stages}
    if not rigid:
        plan["operator_selection"] = "structure plan relations select thread, hinge, slider, and control operators"
    if args.plan:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return

    manifest = {
        "schema_version": 1,
        "status": "running",
        "recipe": str(recipe_path),
        "source_hdf5": str(source_hdf5),
        "stages": {},
        "artifacts": {
            "inspect": str(inspect_output),
            "sam2": str(sam2_output),
            "sam3d": str(sam3d_output),
            "interaction": str(interaction_output),
            **({"archive": str(output / "asset.zip")} if collision_only else {"physics": str(physics_output)}),
        },
    }
    if not rigid:
        manifest["artifacts"].update(
            structure=str(structure_output),
            operator_dispatch=str(structure_output / "operator_dispatch.json"),
        )
    _write_json(output / "pipeline_manifest.json", manifest)
    try:
        _run(inspect_command, env=env)
        manifest["stages"]["inspect"] = "passed"
        _run(sam2_command, env=env)
        manifest["stages"]["sam2"] = "passed"
        _run(sam3d_command, env=env)
        manifest["stages"]["sam3d"] = "passed"
        sam3d_mesh = _sam3d_mesh(sam3d_output)
        if not rigid:
            structure_config = _bind_sam3d_mesh(structure_config, sam3d_mesh)
            tokens["${SAM3D_MESH}"] = sam3d_mesh
            _write_json(structure_resolved, _replace(structure_config, tokens))
            _run(structure_command, env=env)
            manifest["stages"]["structure_and_operators"] = "passed"
        appearance_command[2] = str(sam3d_mesh) if rigid else str(structure_output / "structure_plan.json")
        _run(appearance_command, env=env)
        manifest["stages"]["appearance"] = "passed"
        manifest["artifacts"]["texture_manifest"] = str(appearance_dir / "texture_manifest.json")
        if rigid:
            physics_command = _replace(physics_command, {"${SAM3D_MESH}": sam3d_mesh})
        _run(physics_command, env=env)
        physics_report = json.loads(physics_output.with_name(f"{physics_output.name}.pipeline.json").read_text())
        if collision_only:
            manifest["stages"].update(collision_delivery="passed", physics_estimation="skipped")
            manifest["status"] = "complete"
            return
        if rigid:
            exported = appearance_dir / sam3d_mesh.name
        else:
            structure_plan = json.loads((structure_output / "structure_plan.json").read_text())
            exported = structure_output / structure_plan["assembled_visual"]
        manifest["artifacts"]["fidelity"] = str(fidelity_dir / "fidelity.json")
        _run(_replace(fidelity_command, {"${EXPORTED_VISUAL}": exported}), env=env)
        manifest["stages"]["fidelity"] = "passed"
        physics_status = physics_report["status"]
        manifest["stages"]["collision_mujoco_usdcraft"] = "passed" if physics_status == "physics_validated" else physics_status
        manifest["status"] = "complete" if physics_status == "physics_validated" else physics_status
    except Exception as exc:
        review_path = fidelity_dir / "fidelity.json"
        manifest["status"] = (
            "needs_review" if review_path.is_file()
            and json.loads(review_path.read_text())["status"] == "needs_review"
            else "failed"
        )
        manifest["error"] = str(exc)
        raise
    finally:
        _write_json(output / "pipeline_manifest.json", manifest)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Asset pipeline failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
