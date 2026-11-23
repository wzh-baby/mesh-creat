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
import subprocess
import sys
from pathlib import Path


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
    return config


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES for SAM2/SAM3D")
    parser.add_argument("--plan", action="store_true", help="Print the resolved stage plan without running")
    args = parser.parse_args()

    recipe_path = args.recipe.resolve()
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    base = recipe_path.parent
    output = _resolve(base, recipe["output"])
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
    if not structure_cfg.get("config"):
        raise ValueError("structure.config is required")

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
    structure_config_path = _resolve(base, structure_cfg["config"])
    structure_resolved = output / "resolved" / "structure.json"
    structure_config = json.loads(structure_config_path.read_text(encoding="utf-8"))
    structure_config = _normalise_paths(_replace(structure_config, tokens), structure_config_path.parent)
    structure_config["output"] = str(structure_output)
    structure_resolved.parent.mkdir(parents=True, exist_ok=True)

    physics_image_value = physics_cfg.get(
        "image", "${INSPECT_OUTPUT}/first_frames/RGB_Camera0.png"
    )
    physics_image = _resolve(base, _replace(physics_image_value, tokens))
    structure_workflow = structure_cfg.get("workflow", "structure_only")
    structure_scripts = {
        "structure_only": "structure_only.py",
        "sanitizer": "run_sanitizer_structured.py",
        "whole_first": "run_whole_first_structural.py",
    }
    if structure_workflow not in structure_scripts:
        raise ValueError(f"Unsupported structure.workflow: {structure_workflow}")
    structure_command = [
        mesh_python, str(ROOT / "scripts" / structure_scripts[structure_workflow]), str(structure_resolved)
    ]
    physics_command = [
        physics_python, str(ROOT / "scripts/run_physics_pipeline.py"),
        str(structure_output / "structure_plan.json"), "--image", str(physics_image),
        "--output", str(physics_output), "--interaction-output", str(interaction_output),
        "--backend", physics_cfg.get("backend", "provider"),
        "--mujoco-python", physics_python,
        "--steps", str(physics_cfg.get("steps", 1200)),
    ]
    plan = {
        "source_hdf5": str(source_hdf5),
        "stages": {
            "inspect": inspect_command,
            "sam2": sam2_command,
            "sam3d": sam3d_command,
            "structure": structure_command,
            "physics": physics_command,
        },
        "operator_selection": "structure plan relations select thread, hinge, slider, and control operators",
    }
    if args.plan:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return

    env = dict(os.environ)
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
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
            "structure": str(structure_output),
            "interaction": str(interaction_output),
            "physics": str(physics_output),
            "operator_dispatch": str(structure_output / "operator_dispatch.json"),
        },
    }
    _write_json(output / "pipeline_manifest.json", manifest)
    try:
        _run(inspect_command, env=env)
        manifest["stages"]["inspect"] = "passed"
        _run(sam2_command, env=env)
        manifest["stages"]["sam2"] = "passed"
        _run(sam3d_command, env=env)
        manifest["stages"]["sam3d"] = "passed"
        sam3d_mesh = _sam3d_mesh(sam3d_output)
        structure_config = _bind_sam3d_mesh(structure_config, sam3d_mesh)
        tokens["${SAM3D_MESH}"] = sam3d_mesh
        _write_json(structure_resolved, _replace(structure_config, tokens))
        _run(structure_command, env=env)
        manifest["stages"]["structure_and_operators"] = "passed"
        _run(physics_command, env=env)
        manifest["stages"]["collision_mujoco_usdcraft"] = "passed"
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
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
