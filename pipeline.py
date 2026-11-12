#!/usr/bin/env python3
"""Run HDF5 inspection, SAM2 tracking, and original SAM3D mesh reconstruction."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = {
    "inspect": ("inspect_episode.py", "data"),
    "targets": ("prepare_tracking.py", "data"),
    "seeds": ("review_sam2_seeds.py", "data"),
    "track": ("run_sam2.py", "data"),
    "calibrate": ("check_camera_frames.py", "data"),
    "depth": ("probe_stereo_depth.py", "data"),
    "reconstruct": ("reconstruct.py", "mesh"),
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Stage arguments follow the stage name. Example: pipeline.py reconstruct --help",
    )
    parser.add_argument(
        "--gpu",
        help="CUDA_VISIBLE_DEVICES for this invocation; otherwise inherit environment",
    )
    parser.add_argument("--python-data", type=Path, default=ROOT / ".venv/bin/python")
    parser.add_argument(
        "--python-mesh", type=Path, default=ROOT / ".venv-sam3d/bin/python"
    )
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    script, runtime = STAGES[args.stage]
    python = args.python_data if runtime == "data" else args.python_mesh
    env = dict(os.environ)
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "4")
    if env.get("CUDA_HOME"):
        env["PATH"] = str(Path(env["CUDA_HOME"]) / "bin") + os.pathsep + env["PATH"]
    return subprocess.call(
        [str(python.absolute()), str(ROOT / "scripts" / script), *args.arguments],
        env=env,
        cwd=ROOT,
    )


if __name__ == "__main__":
    sys.exit(main())
