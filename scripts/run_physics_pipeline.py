#!/usr/bin/env python3
"""Run the fail-closed interaction gate and the physics-only USDCraft handoff."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from rigid_physics_plan import candidate_bundle, rigid_plan


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def run(command):
    return subprocess.run(command, cwd=ROOT).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Structure plan, or a triangle mesh with --rigid")
    parser.add_argument("--collision-reference", type=Path, help="Original rigid mesh before UV seam splitting")
    parser.add_argument("--convex-components",type=Path,help="Directory of observed rigid convex collision components")
    parser.add_argument("--rigid", action="store_true", help="Treat the existing mesh as one rigid body")
    parser.add_argument("--meters-per-unit", type=float, help="Metric scale of the rigid source mesh")
    parser.add_argument("--execute-estimation", action="store_true", help="Execute the Codex estimator directly")
    parser.add_argument("--collision-only", action="store_true", help="Publish checked geometry without starting USDCraft")
    parser.add_argument("--archive", type=Path, help="Collision-only ZIP destination")
    parser.add_argument("--prepare-only", action="store_true", help="Validate the input and write the USDCraft config without starting estimation")
    parser.add_argument("--image", type=Path, help="Evidence image for physics estimation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interaction-output", type=Path)
    parser.add_argument("--config-output", type=Path)
    parser.add_argument("--backend", choices=("codex",), default="codex")
    parser.add_argument("--mujoco-python", type=Path)
    parser.add_argument("--collision-mode", choices=("adaptive", "geometry_aligned"), default="adaptive")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--evidence", action="append", default=[])
    parser.add_argument("--bounds", type=Path)
    parser.add_argument("--label")
    args = parser.parse_args()

    if args.archive and not args.collision_only:
        parser.error("--archive requires --collision-only")
    if args.collision_only and (args.prepare_only or args.execute_estimation):
        parser.error("--collision-only conflicts with estimation options")
    if args.collision_reference and not args.rigid:
        parser.error("--collision-reference requires --rigid")
    if args.meters_per_unit is not None and not args.rigid:
        parser.error("--meters-per-unit requires --rigid")
    if not args.collision_only and args.image is None:
        parser.error("--image is required for physics estimation")
    source = args.source.resolve()
    image = args.image.resolve() if args.image else None
    if not args.collision_only and not image.is_file():
        raise ValueError(f"Missing evidence image: {image}")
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
    if not args.collision_only and output.exists():
        raise ValueError(f"USDCraft output already exists: {output}")
    if interaction.exists():
        raise ValueError(f"Interaction output already exists: {interaction}")
    if not args.collision_only and config.exists():
        raise ValueError(f"USDCraft config already exists: {config}")

    plan = source
    if args.rigid:
        plan = output.with_name(f"{output.name}.rigid-plan.json")
        if plan.exists():
            raise FileExistsError(f"Rigid plan already exists: {plan}")
        rigid = rigid_plan(source, meters_per_unit=args.meters_per_unit)
        if args.collision_reference:
            rigid["photo_visuals"] = True
            rigid["parts"][0]["collision_reference"] = str(args.collision_reference.resolve())
        if args.convex_components:
            cells=sorted(args.convex_components.resolve().glob("*.obj"))
            if not cells:raise ValueError("Missing declared rigid convex components")
            rigid["parts"][0]["collision_candidates"] = candidate_bundle(args.collision_reference or source, cells)
        write_json(plan, rigid)

    report = {
        "schema_version": 1,
        "status": "running",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "structure_plan": str(plan),
        "image": str(image) if image else None,
        "interaction_output": str(interaction),
        "config": str(config),
        "output": str(output),
        "backend": args.backend,
    }
    if args.rigid:
        report["rigid_source_mesh"] = str(source)
    write_json(report_path, report)
    mujoco = args.mujoco_python or Path(".venv-mujoco-preview/bin/python")
    if not mujoco.is_absolute():
        mujoco = (ROOT / mujoco).absolute()
    if not mujoco.is_file():
        mujoco = Path(sys.executable)
    interaction_command = [
        str(mujoco),
        str(ROOT / "scripts/compile_interaction.py"),
        str(plan),
        "--output",
        str(interaction),
        "--mujoco-python",
        str(mujoco),
        "--steps",
        str(args.steps),
        "--collision-mode",
        args.collision_mode,
    ]
    code = run(interaction_command)
    report["interaction_exit_code"] = code
    if code:
        report.update(status="interaction_failed", failure_stage="interaction")
        write_json(report_path, report)
        return code

    if args.collision_only:
        archive = args.archive.resolve() if args.archive else output.parent / "asset.zip"
        code = run([str(mujoco), str(ROOT / "scripts/collision_delivery.py"),
                    str(plan), str(interaction), str(archive)])
        report.update(status="collision_delivery_failed" if code else "collision_validated",
                      physics_estimation="skipped")
        if not code:
            report["archive"] = str(archive)
            print(archive)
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
        args.label or ("rigid-asset" if args.rigid else "articulated-asset"),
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

    if args.prepare_only:
        report["status"] = "physics_prepared"
        write_json(report_path, report)
        print(config)
        return 0

    run_command = [
        str(mujoco),
        str(ROOT / "scripts/run_usdcraft.py"),
        str(config),
    ]
    if args.execute_estimation:
        run_command.extend(["--direct", "--max-repairs", "0"])
    code = run(run_command)
    report["usdcraft_exit_code"] = code
    manifest = output / "manifest.json"
    if code == 0 and not manifest.is_file() and not args.execute_estimation:
        report["status"] = "awaiting_confirmation"
        write_json(report_path, report)
        return 0
    result = json.loads(manifest.read_text()) if manifest.is_file() else {}
    completed = (code == 0 and bool(result.get("record_id")) and result.get("physics_ok") is True
                 and result.get("status") in {"validated", "physics_validated"})
    report["record_id"] = result.get("record_id")
    report.update(status="physics_validated" if completed else "usdcraft_failed",
                  failure_stage=None if completed else "usdcraft",
                  manifest=str(manifest) if completed else None)
    if not completed and code == 0:
        code = 1
    write_json(report_path, report)
    return code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Physics pipeline error: {exc}", file=sys.stderr)
        raise SystemExit(1)
