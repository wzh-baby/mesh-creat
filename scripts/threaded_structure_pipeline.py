"""Shared entry point for geometry-only threaded structure compilation.

The upstream stage writes a source structure plan.  This module invokes the
single thread interface compiler, then exposes its compiled part paths through
the caller's structure plan so collision compilation and physics handoff use
the same geometry.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

from thread_interface_compiler import compile_thread_plan


def _write(path: Path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def compile_threaded_structure(
    source_plan: Path,
    *,
    output_dir: Path | None = None,
    feature_plan: Path | None = None,
    source_hdf5: str | None = None,
    compiled_name: str = "thread_compiled",
):
    """Compile one source plan and make the compiled plan the public plan.

    ``source_plan`` remains available as an audit artifact.  The public plan
    is rewritten with paths relative to its original directory, which keeps
    the existing interaction and physics entry points unchanged.
    """
    source_plan = Path(source_plan).resolve()
    source_record = json.loads(source_plan.read_text(encoding="utf-8"))
    output_dir = Path(output_dir or source_plan.parent).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source_copy = output_dir / "source_structure_plan.json"
    if source_plan == source_copy:
        source_copy = output_dir / "source_structure_plan.input.json"
    compiled_dir = output_dir / compiled_name
    if compiled_dir.exists():
        raise FileExistsError(f"Thread compilation output already exists: {compiled_dir}")

    _, report = compile_thread_plan(
        source_plan,
        compiled_dir,
        feature_plan=feature_plan,
        source_hdf5=source_hdf5,
        include_feature_geometry=not bool(source_record.get("feature_geometry_in_source", False)),
    )
    compiled_plan_path = compiled_dir / "structure_plan.json"
    compiled_plan = json.loads(compiled_plan_path.read_text(encoding="utf-8"))
    public_plan = copy.deepcopy(compiled_plan)
    public_plan["source_structure_plan"] = source_copy.name
    public_plan["compiled_structure_plan"] = f"{compiled_name}/structure_plan.json"
    public_plan["thread_interface_report"] = f"{compiled_name}/thread_interface_report.json"
    public_plan["compiled_geometry_root"] = compiled_name
    for part in public_plan.get("parts", []):
        part["visual"] = f"{compiled_name}/{part['visual']}"
        part["collision"] = f"{compiled_name}/{part['collision']}"
        for key in ("material", "texture"):
            if part.get(key):
                part[key] = f"{compiled_name}/{part[key]}"
    if public_plan.get("assembled_visual"):
        public_plan["assembled_visual"] = f"{compiled_name}/{public_plan['assembled_visual']}"
    _write(output_dir / "structure_plan.json", public_plan)
    if source_plan != source_copy:
        shutil.copy2(source_plan, source_copy)
    shutil.copy2(compiled_dir / "thread_interface_report.json", output_dir / "thread_interface_report.json")
    _write(output_dir / "thread_compile_manifest.json", {
        "status": "thread_geometry_ready" if report.get("status") == "passed" else "failed",
        "source_structure_plan": str(source_copy),
        "compiled_structure_plan": str(compiled_plan_path),
        "report": "thread_interface_report.json",
        "geometry_policy": "compiled thread geometry and inferred neck extension are the public visual and collision source",
        "feature_geometry_in_source": bool(source_record.get("feature_geometry_in_source", False)),
    })
    return output_dir / "structure_plan.json", report

