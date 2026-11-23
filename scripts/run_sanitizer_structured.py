#!/usr/bin/env python3
"""Run the structured sanitizer assembly from a JSON configuration."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from structure_operator_dispatch import compile_required_operators


def resolve(base, value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--no-thread-compile", action="store_true", help="Keep the source partition plan without compiling its screw interface")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    base = config_path.parent
    command = [
        sys.executable,
        str(Path(__file__).with_name("build_sanitizer_structured.py")),
        "--whole", str(resolve(base, config["whole_mesh"])),
        "--output", str(resolve(base, config["output"])),
        "--interface-y", str(config.get("interface_y", 0.305)),
        "--pitch", str(config.get("pitch_m", 0.004)),
        "--turns", str(config.get("turns", 4.0)),
    ]
    subprocess.check_call(command, cwd=Path(__file__).resolve().parents[1])
    plan = resolve(base, config["output"]) / "structure_plan.json"
    record = json.loads(plan.read_text(encoding="utf-8"))
    record["evidence_config"] = str(config_path)
    record["evidence"] = config.get("evidence", "")
    plan.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.no_thread_compile and config.get("thread_compile", True):
        compiled_plan, _ = compile_required_operators(
            plan,
            output_dir=resolve(base, config["output"]),
            feature_plan=resolve(base, config["feature_plan"]) if config.get("feature_plan") else None,
            source_hdf5=config.get("source_hdf5"),
        )
        print(compiled_plan)


if __name__ == "__main__":
    main()
