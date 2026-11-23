#!/usr/bin/env python3
"""Infer supported functional voids from raw RGB, without seeing any candidate mesh."""

import argparse
import json
from pathlib import Path

from observe_articulation import STRING, array, digest, infer, obj, save
from validate_structure import load_structure

SCHEMA = obj(
    {
        "assessments": array(
            obj(
                {
                    "part_id": STRING,
                    "kind": {
                        "type": "string",
                        "enum": ["raised_panel_grip", "other", "uncertain"],
                    },
                    "support_part_id": STRING,
                    "raw_frame_ids": array(STRING),
                    "description": STRING,
                }
            )
        ),
        "limitations": array(STRING),
    }
)


def validate_requirements(report, structure):
    packet = load_structure(structure)
    if report.get("structure_sha256") != digest(structure):
        raise ValueError("Functional requirements do not match raw evidence")
    parts = {
        p["id"]: p for p in packet["inventory"]["parts"] if p["certainty"] == "observed"
    }
    assessments = report["assessments"]
    if len(assessments) != len(parts) or {a["part_id"] for a in assessments} != set(
        parts
    ):
        raise ValueError("Functional observation must assess every observed part")
    frames = {c["id"] for c in packet["crops"]}
    for item in assessments:
        if item["kind"] not in {"raised_panel_grip", "other", "uncertain"}:
            raise ValueError("Unknown functional topology")
        evidence = set(item["raw_frame_ids"])
        if not evidence <= frames:
            raise ValueError("Unknown functional evidence frame")
        if item["kind"] == "raised_panel_grip":
            support = item["support_part_id"]
            if len(evidence) < 2 or support not in parts or support == item["part_id"]:
                raise ValueError(
                    "A raised grip needs two raw frames and a distinct support"
                )
            if parts[support]["attachment"] != parts[item["part_id"]]["attachment"]:
                raise ValueError(
                    "Grip and panel must belong to the same moving/fixed link"
                )
    return report


def load_requirements(path, structure):
    return validate_requirements(json.loads(Path(path).read_text()), structure)


def observe(structure, output, model=None, reasoning=None):
    structure, output = Path(structure).resolve(), Path(output).resolve()
    packet = load_structure(structure)
    output.mkdir(parents=True, exist_ok=False)
    parts = [p for p in packet["inventory"]["parts"] if p["certainty"] == "observed"]
    index = [
        {"image": i + 1, "frame_id": c["id"]} for i, c in enumerate(packet["crops"])
    ]
    result = infer(
        output,
        "requirements",
        [structure.parent / c["crop"] for c in packet["crops"]],
        "Use only the attached raw RGB images; do not call tools or read files. Assess EVERY "
        "listed part for functional negative space, not just silhouette. Image index: "
        + json.dumps(index)
        + ". "
        "raised_panel_grip means a grip standing off a broad, approximately planar support, "
        "with a real finger opening behind the bar and between its attachments. It cannot be "
        "represented by a solid bar flush against that panel. Require two distinct raw frames "
        "to corroborate this topology, name the support part from the inventory, and describe "
        "the opening. Do not infer an opening from a handle's name alone. Use other for a "
        "solid knob, recessed pocket, curved-body loop or non-grip part; use uncertain when "
        "occlusion prevents determination. Do not invent metric dimensions or a human finger "
        "size. This classifier covers raised panel grips, not every affordance. Inventory: "
        + json.dumps(parts, ensure_ascii=False),
        SCHEMA,
        model,
        reasoning,
    )
    report = {
        "schema_version": 1,
        "structure_sha256": digest(structure),
        "model": model or "CLI default",
        "reasoning": reasoning or "CLI default",
        **result,
    }
    validate_requirements(report, structure)
    save(output / "functional_requirements.json", report)
    return output / "functional_requirements.json"


def guidance(report):
    return (
        " FUNCTIONAL FREE-SPACE CONTRACT: "
        + json.dumps(report["assessments"], ensure_ascii=False)
        + " For each raised_panel_grip, build a bridge grip offset from its support with "
        "end attachments and a genuinely empty grasping region. Preserve the opening in "
        "BOTH visual and collision geometry; a single convex hull across a U-shaped handle "
        "fills the grip and fails. Use separate colliders for bar and attachments. Keep "
        "part_id or part_id__subpart names. Include executable clearance checks and inspect "
        "a close oblique/side view before finishing. Derive proportions from raw images; "
        "do not invent measured physical dimensions."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--reasoning")
    args = parser.parse_args()
    print(observe(args.structure, args.output, args.model, args.reasoning))
