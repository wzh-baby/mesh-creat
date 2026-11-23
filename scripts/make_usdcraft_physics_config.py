#!/usr/bin/env python3
"""Create a physics-only USDCraft config from structure_plan.json."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def _load_bounds(path):
    if path is None:
        return {}
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError("physics bounds must be a JSON object")
    return value


def build_config(
    structure_plan,
    *,
    image,
    output,
    run_output,
    interaction_manifest=None,
    backend="provider",
    label="articulated-asset",
    evidence=(),
    bounds=None,
):
    plan_path = Path(structure_plan).resolve()
    plan = json.loads(plan_path.read_text())
    if plan.get("mode") != "structure_only" or not plan.get("physics_pending"):
        raise ValueError("structure_plan must be a pending structure-only handoff")
    feature_status = plan.get("feature_status")
    if feature_status is not None and feature_status != "passed":
        raise ValueError(
            f"Geometry feature audit is {feature_status}; resolve feature geometry before USDCraft"
        )
    assembled = (plan_path.parent / plan["assembled_visual"]).resolve()
    if not assembled.is_file():
        raise ValueError(f"Missing assembled visual mesh: {assembled}")
    image = Path(image).resolve()
    if not image.is_file():
        raise ValueError(f"Missing image: {image}")
    interaction = (
        Path(interaction_manifest).resolve()
        if interaction_manifest
        else (plan_path.parent / "interaction" / "manifest.json").resolve()
    )
    if not interaction.is_file():
        raise ValueError(
            "Missing interaction manifest; run pipeline.py interaction first: "
            f"{interaction}"
        )
    interaction_record = json.loads(interaction.read_text())
    if (
        interaction_record.get("status") != "interaction_ready"
        or not interaction_record.get("ready_for_usdcraft")
    ):
        raise ValueError(
            "Interaction validation failed; USDCraft handoff is blocked. "
            f"Read {interaction.parent / 'interaction_validation.json'}"
        )
    hinge_count = sum(
        joint.get("type", joint.get("relation", "fixed"))
        in ("revolute", "screw", "thread")
        for joint in plan.get("joints", [])
    )
    configured_evidence = [str(item) for item in evidence if str(item).strip()]
    configured_evidence.extend(
        item
        for item in (
            f"structure_plan={plan_path}",
            f"interaction_validation={interaction.parent / 'interaction_validation.json'}",
            f"source_hdf5={plan.get('source_hdf5', 'unspecified')}",
        )
        if item not in configured_evidence
    )
    config = {
        "source_mesh": str(assembled),
        "image": str(image),
        "structure_plan": str(plan_path),
        "interaction_manifest": str(interaction),
        "physics_only": True,
        "output": str(Path(run_output).resolve()),
        "backend": backend,
        "options": {
            "label": label,
            "mesh_cleanup": False,
            "image_observation": False,
            "guidance": "Estimate physical properties and compile the articulated simulator asset. Preserve the supplied structure-only handoff exactly.",
        },
        "physics": {"evidence": configured_evidence, "bounds": bounds or {}},
        "validation": {
            "min_hinges": hinge_count,
            "required_joints": [joint["name"] for joint in plan.get("joints", [])],
        },
    }
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure_plan", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-output", type=Path, required=True)
    parser.add_argument("--interaction-manifest", type=Path)
    parser.add_argument("--backend", choices=("provider", "codex"), default="provider")
    parser.add_argument("--label", default="articulated-asset")
    parser.add_argument("--evidence", action="append", default=[])
    parser.add_argument("--bounds", type=Path)
    args = parser.parse_args()
    build_config(
        args.structure_plan,
        image=args.image,
        output=args.output,
        run_output=args.run_output,
        interaction_manifest=args.interaction_manifest,
        backend=args.backend,
        label=args.label,
        evidence=args.evidence,
        bounds=_load_bounds(args.bounds),
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
