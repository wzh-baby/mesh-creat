#!/usr/bin/env python3
"""Compile a fail-closed interactive asset before the USDCraft handoff.

The stage validates the structure contract, derives collisions from the same
part surfaces, and runs the MuJoCo gate.  A directory can be produced with a
diagnostic report on failure, but it never receives ``interaction_ready``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from compile_collision import compile_collision, digest
from interaction_contract import InteractionContractError, load_and_normalize


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _run_mujoco(plan, collision, report, python, steps):
    script = Path(__file__).with_name("validate_mujoco_interaction.py")
    command = [str(python), str(script), str(plan), str(collision), "--output", str(report), "--steps", str(steps)]
    try:
        completed = subprocess.run(command, cwd=Path(__file__).parents[1], text=True, capture_output=True)
    except OSError as exc:
        _write(report, {"status": "failed", "code": "MUJOCO_VALIDATOR_CRASHED", "reason": str(exc)})
        return json.loads(report.read_text())
    if not report.is_file():
        _write(report, {"status": "failed", "code": "MUJOCO_VALIDATOR_CRASHED", "stdout": completed.stdout, "stderr": completed.stderr})
    return json.loads(report.read_text())


def compile_interaction(structure_plan, output, *, mujoco_python=None, skip_mujoco=False, steps=1200, collision_mode="adaptive"):
    structure_plan = Path(structure_plan).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        contract = load_and_normalize(structure_plan)
    except Exception as exc:
        output.mkdir()
        _write(output / "interaction_validation.json", {"status": "failed", "code": "INTERACTION_CONTRACT_FAILED", "reason": str(exc)})
        _write(output / "manifest.json", {"status": "failed", "ready_for_usdcraft": False})
        return output, False

    with TemporaryDirectory(dir=output.parent) as temporary:
        temporary = Path(temporary)
        collision = temporary / "collision"
        try:
            compile_collision(structure_plan, collision, mode=collision_mode)
        except Exception as exc:
            output.mkdir()
            _write(output / "interaction_validation.json", {
                "status": "failed",
                "code": "COLLISION_COMPILATION_FAILED",
                "reason": str(exc),
            })
            _write(output / "manifest.json", {"status": "failed", "ready_for_usdcraft": False})
            return output, False
        report = temporary / "interaction_validation.json"
        if skip_mujoco:
            validation = {"status": "skipped", "code": "MUJOCO_VALIDATION_SKIPPED"}
            _write(report, validation)
        else:
            if mujoco_python is None:
                mujoco_python = os.environ.get("MUJOCO_PYTHON") or str(Path(__file__).parents[1] / ".venv-mujoco-preview/bin/python")
            validation = _run_mujoco(structure_plan, collision, report, mujoco_python, steps)
        manifest = {
            "schema_version": 1,
            "status": "interaction_ready" if validation.get("status") == "passed" else "failed",
            "ready_for_usdcraft": validation.get("status") == "passed",
            "structure_plan": str(structure_plan),
            "contract": contract,
            "collision": "collision",
            "collision_mode": collision_mode,
            "collision_plan_sha256": digest(collision / "collision_plan.json"),
            "validation": "interaction_validation.json",
            "physics_scope": "USDCraft estimates mass, inertia, friction, and contact parameters only",
        }
        if validation.get("status") == "passed":
            (temporary / "interaction_contract.json").write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n")
        _write(temporary / "manifest.json", manifest)
        temporary.rename(output)
    return output, validation.get("status") == "passed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure_plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mujoco-python", type=Path)
    parser.add_argument("--skip-mujoco", action="store_true", help="Only compile the contract for debugging; never marks the asset ready")
    parser.add_argument("--collision-mode", choices=("adaptive", "geometry_aligned"), default="adaptive")
    parser.add_argument("--steps", type=int, default=1200)
    args = parser.parse_args()
    output, ready = compile_interaction(args.structure_plan, args.output, mujoco_python=args.mujoco_python, skip_mujoco=args.skip_mujoco, steps=args.steps, collision_mode=args.collision_mode)
    print(output)
    if not ready:
        report = output / "interaction_validation.json"
        if report.is_file():
            print(report.read_text(), file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()

