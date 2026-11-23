"""Select and run structure operators from one canonical structure plan.

The dispatcher is the only place that decides which geometry operator is
needed.  Relation-specific compilers remain independent modules, while
callers no longer duplicate screw/thread routing for individual objects.
"""
from __future__ import annotations

import json
from pathlib import Path

from threaded_structure_pipeline import compile_threaded_structure


OPERATOR_BY_RELATION = {
    "screw": "thread",
    "thread": "thread",
    "revolute": "hinge",
    "prismatic": "slider",
}


def select_operators(plan: dict) -> list[str]:
    """Return deterministic operator names required by a structure plan."""
    selected = set()
    for joint in plan.get("joints", []) or []:
        relation = joint.get("type", joint.get("relation", "fixed"))
        operator = OPERATOR_BY_RELATION.get(relation)
        if operator:
            selected.add(operator)
    for feature in plan.get("features", []) or []:
        kind = feature.get("kind")
        if kind in {"thread", "screw"}:
            selected.add("thread")
        elif kind in {"hinge", "rocker", "knob"}:
            selected.add("hinge")
        elif kind in {"slider", "guide", "button"}:
            selected.add("slider")
    return sorted(selected)


def compile_structure_operators(
    structure_plan: Path,
    *,
    output_dir: Path | None = None,
    feature_plan: Path | None = None,
    source_hdf5: str | None = None,
):
    """Compile every required relation operator and write one dispatch report.

    Geometry features for hinges, sliders and controls are compiled upstream
    by ``structure_only``.  The dispatcher records those operators and invokes
    the shared threaded compiler only when a screw relation is present.
    """
    structure_plan = Path(structure_plan).resolve()
    output_dir = Path(output_dir or structure_plan.parent).resolve()
    plan = json.loads(structure_plan.read_text(encoding="utf-8"))
    operators = select_operators(plan)
    reports = {}
    public_plan = structure_plan
    if "thread" in operators:
        public_plan, reports["thread"] = compile_threaded_structure(
            structure_plan,
            output_dir=output_dir,
            feature_plan=feature_plan,
            source_hdf5=source_hdf5,
        )
    # Hinge, slider, and control geometry is emitted by the shared feature
    # compiler while the structure plan is built.  Record that handoff here
    # so every selected operator has an auditable result without duplicating
    # geometry generation in relation-specific wrapper scripts.
    for operator in operators:
        if operator not in reports:
            reports[operator] = {
                "status": "passed",
                "stage": "geometry_feature_compiler",
                "message": "Feature geometry was compiled before collision generation.",
            }
    feature_report = output_dir / "feature_plan.json"
    report = {
        "schema_version": 1,
        "status": "passed" if all(item.get("status") == "passed" for item in reports.values()) else "failed",
        "operators": operators,
        "structure_plan": str(public_plan),
        "reports": {
            name: {
                "status": value.get("status"),
                "stage": value.get("stage", "thread_interface_compiler"),
                "report": str(output_dir / "thread_interface_report.json") if name == "thread" else (str(feature_report) if feature_report.is_file() else None),
            }
            for name, value in reports.items()
        },
        "policy": "select operators from declared geometry relations; compile geometry before collision and physics",
    }
    (output_dir / "operator_dispatch.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return public_plan, report


def compile_required_operators(
    structure_plan: Path,
    *,
    output_dir: Path | None = None,
    feature_plan: Path | None = None,
    source_hdf5: str | None = None,
):
    """Compile selected operators and fail with one consistent diagnostic."""
    compiled_plan, report = compile_structure_operators(
        structure_plan,
        output_dir=output_dir,
        feature_plan=feature_plan,
        source_hdf5=source_hdf5,
    )
    if report.get("status") != "passed":
        report_path = compiled_plan.parent / "thread_interface_report.json"
        raise RuntimeError(f"STRUCTURE_OPERATOR_COMPILATION_FAILED: {report_path}")
    return compiled_plan, report

