#!/usr/bin/env python3
"""Compile a structure plan through the shared screw/thread geometry stage."""
from __future__ import annotations

import argparse
from pathlib import Path

from threaded_structure_pipeline import compile_threaded_structure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure_plan", type=Path)
    parser.add_argument("--feature-plan", type=Path)
    parser.add_argument("--source-hdf5")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compiled-name", default="thread_compiled")
    args = parser.parse_args()
    plan, report = compile_threaded_structure(
        args.structure_plan,
        output_dir=args.output,
        feature_plan=args.feature_plan,
        source_hdf5=args.source_hdf5,
        compiled_name=args.compiled_name,
    )
    print(plan)
    if report.get("status") != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
