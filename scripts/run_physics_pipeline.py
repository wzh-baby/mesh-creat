#!/usr/bin/env python3
"""Run the fail-closed interaction gate and the physics-only USDCraft handoff."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def run(command):
    return subprocess.run(command, cwd=ROOT).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure_plan", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interaction-output", type=Path)
    parser.add_argument("--config-output", type=Path)
    parser.add_argument("--backend", choices=("provider", "codex"), default="provider")
    parser.add_argument("--mujoco-python", type=Path)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--evidence", action="append", default=[])
    parser.add_argument("--bounds", type=Path)
    parser.add_argument("--label", default="articulated-asset")
    args = parser.parse_args()

    plan = args.structure_plan.resolve()
    image = args.image.resolve()
    output = args.output.resolve()
    interaction = (
        args.interaction_output.resolve()
        if args.interaction_output
        else output.parent / f"{output.name}-interaction"
    )
    config = (
        args.config_output.resolve()
        if args.config_output
        else output.parent / f"{output.name}.usdcraft.json"
    )
    report_path = output.parent / f"{output.name}.pipeline.json"
    if output.exists():
        raise ValueError(f"USDCraft output already exists: {output}")
    if interaction.exists():
        raise ValueError(f"Interaction output already exists: {interaction}")
    if config.exists():
        raise ValueError(f"USDCraft config already exists: {config}")

    report = {
        "schema_version": 1,
        "status": "running",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "structure_plan": str(plan),
        "image": str(image),
        "interaction_output": str(interaction),
        "config": str(config),
        "output": str(output),
        "backend": args.backend,
    }
    write_json(report_path, report)
    mujoco = args.mujoco_python or Path(".venv-mujoco-preview/bin/python")
    if not mujoco.is_absolute():
        mujoco = (ROOT / mujoco).resolve()
    if not mujoco.is_file():
        mujoco = Path(sys.executable)
    interaction_command = [
        sys.executable,
        str(ROOT / "scripts/compile_interaction.py"),
        str(plan),
        "--output",
        str(interaction),
        "--mujoco-python",
        str(mujoco),
        "--steps",
        str(args.steps),
    ]
    code = run(interaction_command)
    report["interaction_exit_code"] = code
    if code:
        report.update(status="interaction_failed", failure_stage="interaction")
        write_json(report_path, report)
        return code

    config_command = [
        sys.executable,
        str(ROOT / "scripts/make_usdcraft_physics_config.py"),
        str(plan),
        "--image",
        str(image),
        "--output",
        str(config),
        "--run-output",
        str(output),
        "--interaction-manifest",
        str(interaction / "manifest.json"),
        "--backend",
        args.backend,
        "--label",
        args.label,
    ]
    for evidence in args.evidence:
        config_command.extend(["--evidence", evidence])
    if args.bounds:
        config_command.extend(["--bounds", str(args.bounds.resolve())])
    code = run(config_command)
    report["config_exit_code"] = code
    if code:
        report.update(status="config_failed", failure_stage="config")
        write_json(report_path, report)
        return code

    run_command = [
        sys.executable,
        str(ROOT / "scripts/run_usdcraft.py"),
        str(config),
    ]
    code = run(run_command)
    report["usdcraft_exit_code"] = code
    report.update(
        status="physics_validated" if code == 0 else "usdcraft_failed",
        failure_stage=None if code == 0 else "usdcraft",
        manifest=str(output / "manifest.json") if code == 0 else None,
    )
    write_json(report_path, report)
    return code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Physics pipeline error: {exc}", file=sys.stderr)
        raise SystemExit(1)
