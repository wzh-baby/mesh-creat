#!/usr/bin/env python3
"""Prepare inputs, reconstruct multiview meshes, preview, and export rigid assets."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = {
    "inspect": ("inspect_episode.py", "data"),
    "targets": ("prepare_tracking.py", "data"),
    "seeds": ("review_sam2_seeds.py", "data"),
    "track": ("run_sam2.py", "data"),
    "calibrate": ("check_camera_frames.py", "data"),
    "depth": ("probe_stereo_depth.py", "data"),
    "reconstruct": ("run_sam3d_multiview.py", "mesh"),
    "multiview": ("run_sam3d_multiview.py", "mesh"),
    "partwise-screw": ("run_partwise_screw.py", "mesh"),
    "partwise": ("run_partwise_screw.py", "mesh"),
    "whole-first": ("run_whole_first_structural.py", "mesh"),
    "structured-sanitizer": ("run_sanitizer_structured.py", "mesh"),
    "export-rigid": ("export_rigid.py", "mesh"),
    "preview": ("preview_mesh.py", "mesh"),
    "compile-collision": ("compile_collision.py", "physics"),
    "collision": ("compile_collision.py", "physics"),
    "structure-only": ("structure_only.py", "mesh"),
    "structured": ("structure_only.py", "mesh"),
    "geometry-features": ("geometry_feature_compiler.py", "host"),
    "feature-compile": ("geometry_feature_compiler.py", "host"),
    "thread-interface": ("thread_interface_compiler.py", "host"),
    "compile-thread-interface": ("thread_interface_compiler.py", "host"),
    "threaded-structure": ("run_threaded_structure.py", "host"),
    "compile-interaction": ("compile_interaction.py", "physics"),
    "interaction": ("compile_interaction.py", "physics"),
    "validate-mujoco": ("validate_mujoco_interaction.py", "physics"),
    "mujoco": ("validate_mujoco_interaction.py", "physics"),
    "make-physics-config": ("make_usdcraft_physics_config.py", "data"),
    "articulate": ("run_usdcraft.py", "host"),
    "physics": ("run_physics_pipeline.py", "host"),
    "deliver": ("asset_delivery.py", "physics"),
    "asset-pipeline": ("run_asset_pipeline.py", "host"),
}


def default_python(kind):
    configured = os.environ.get(f"{kind.upper()}_PYTHON")
    if configured:
        return Path(configured)
    local = ROOT / (".venv" if kind == "data" else ".venv-sam3d") / "bin/python"
    return local if local.is_file() else Path(sys.executable)


def default_physics_python():
    configured = os.environ.get("MUJOCO_PYTHON")
    if configured:
        return Path(configured)
    local = ROOT / ".venv-mujoco-preview/bin/python"
    return local if local.is_file() else Path(sys.executable)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Stage arguments follow the stage name. Example: pipeline.py reconstruct --help",
    )
    parser.add_argument(
        "--gpu",
        help="CUDA_VISIBLE_DEVICES for this invocation; otherwise inherit environment",
    )
    parser.add_argument("--python-data", type=Path, default=default_python("data"))
    parser.add_argument("--python-mesh", type=Path, default=default_python("mesh"))
    parser.add_argument(
        "--python-physics",
        type=Path,
        default=default_physics_python(),
    )
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    script, runtime = STAGES[args.stage]
    python = {
        "data": args.python_data,
        "mesh": args.python_mesh,
        "host": Path(sys.executable),
        "physics": args.python_physics,
    }[runtime]
    env = dict(os.environ)
    if args.stage == "export-rigid":
        from scripts.sam3d_common import mesh_library_environment
        env = mesh_library_environment(env)
    # Open3D is loaded by the geometry-quality gate. On this host the Conda
    # runtime ships an older libstdc++ than Open3D needs, so the normal
    # pipeline entry point must preload the system library itself.
    system_stdlib = Path("/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
    if system_stdlib.is_file():
        existing_preload = env.get("LD_PRELOAD")
        env["LD_PRELOAD"] = str(system_stdlib) if not existing_preload else str(system_stdlib) + os.pathsep + existing_preload
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
    # The asset pipeline launches all stages from one command.  Preserve the
    # same isolated data, mesh, and physics runtimes used by the individual
    # compatibility entry points.
    env["DATA_PYTHON"] = str(args.python_data.absolute())
    env["MESH_PYTHON"] = str(args.python_mesh.absolute())
    env["MUJOCO_PYTHON"] = str(args.python_physics.absolute())
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "4")
    if env.get("CUDA_HOME"):
        env["PATH"] = str(Path(env["CUDA_HOME"]) / "bin") + os.pathsep + env["PATH"]
    stage_arguments = list(args.arguments)
    if args.stage in {"interaction", "compile-interaction", "physics"} and "--mujoco-python" not in stage_arguments and "--skip-mujoco" not in stage_arguments:
        stage_arguments.extend(["--mujoco-python", str(args.python_physics.absolute())])
    return subprocess.call(
        [str(python.absolute()), str(ROOT / "scripts" / script), *stage_arguments],
        env=env,
        cwd=None if args.stage in {"asset-pipeline", "deliver"} else ROOT,
    )


if __name__ == "__main__":
    sys.exit(main())
