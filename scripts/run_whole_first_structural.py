#!/usr/bin/env python3
"""Run whole-surface structural partitioning from an evidence config."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from structure_operator_dispatch import compile_required_operators


def resolve(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--no-thread-compile", action="store_true", help="Keep the source partition plan without compiling its screw interface")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    base = config_path.parent
    whole = resolve(base, config["whole_mesh"])
    output = resolve(base, config["output"])
    interface = config.get("interface", {})
    command = [
        sys.executable,
        str(Path(__file__).with_name("build_whole_first_sanitizer.py")),
        "--whole",
        str(whole),
        "--output",
        str(output),
        "--pitch",
        str(config.get("pitch_m", 0.004)),
        "--turns",
        str(config.get("turns", 4.0)),
    ]
    if interface.get("canonical_y") is not None:
        command.extend(["--interface-y", str(interface["canonical_y"])])
    subprocess.check_call(command, cwd=Path(__file__).resolve().parents[1])
    plan = output / "structure_plan.json"
    if plan.exists():
        record = json.loads(plan.read_text(encoding="utf-8"))
        record["evidence_config"] = str(config_path)
        record["interface_evidence"] = {**record.get("interface_evidence", {}), **interface}
        plan.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        if not args.no_thread_compile and config.get("thread_compile", True):
            compiled_plan, _ = compile_required_operators(
                plan,
                output_dir=output,
                feature_plan=resolve(base, config["feature_plan"]) if config.get("feature_plan") else None,
                source_hdf5=config.get("source_hdf5"),
            )
            print(compiled_plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
