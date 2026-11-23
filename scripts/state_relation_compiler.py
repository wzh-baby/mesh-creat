#!/usr/bin/env python3
"""Compile RGB state observations into a geometry-only motion contract.

The compiler checks the relation between raw RGB state labels and the parts
already declared by a structure plan. It does not estimate camera pose, mass,
inertia, friction, or contact.
"""
from __future__ import annotations

import json
import re
from pathlib import Path


class StateRelationError(ValueError):
    pass


STATES = {"fixed", "closed", "partial", "open", "unknown"}
RELATIONS = {"fixed", "revolute", "prismatic", "screw", "thread"}


def _part_names(parts):
    names = [part.get("name") for part in parts]
    if not names or len(set(names)) != len(names) or any(
        not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name)
        for name in names
    ):
        raise StateRelationError("State tracking requires unique named parts")
    return names


def compile_state_tracking(state_tracking, parts, joints, evidence_ids=None):
    """Return a deterministic state contract for the structure compiler."""
    if not isinstance(state_tracking, dict):
        raise StateRelationError("state_tracking must be an object")
    names = _part_names(parts)
    allowed_frames = set(evidence_ids or [])
    observations = state_tracking.get("observations")
    if not isinstance(observations, list) or len(observations) < 2:
        raise StateRelationError("State tracking needs at least two RGB observations")
    normalized = []
    seen_frames = set()
    states_by_part = {name: set() for name in names}
    component = state_tracking.get("component")
    if component is not None and component not in names:
        raise StateRelationError(f"Unknown tracked component: {component}")
    for item in observations:
        if not isinstance(item, dict):
            raise StateRelationError("Each state observation must be an object")
        frame_id = item.get("frame_id")
        if not isinstance(frame_id, str) or not frame_id or frame_id in seen_frames:
            raise StateRelationError("State observations need unique frame_id values")
        if allowed_frames and frame_id not in allowed_frames:
            raise StateRelationError(f"State frame is missing from raw RGB evidence: {frame_id}")
        seen_frames.add(frame_id)
        state = item.get("state")
        if state is not None and state not in STATES:
            raise StateRelationError(f"Unsupported state {state!r} for {frame_id}")
        part_states = item.get("part_states", {})
        if not isinstance(part_states, dict):
            raise StateRelationError(f"part_states must be an object for {frame_id}")
        if component and state is not None:
            part_states = {component: state, **part_states}
        for part, value in part_states.items():
            if part not in names:
                raise StateRelationError(f"Unknown part {part!r} in state {frame_id}")
            if value not in STATES:
                raise StateRelationError(f"Unsupported state {value!r} for {part}")
            states_by_part[part].add(value)
        normalized.append({
            "frame_id": frame_id,
            **({"state": state} if state is not None else {}),
            "part_states": dict(sorted(part_states.items())),
            **({"interior_visible": bool(item["interior_visible"])} if "interior_visible" in item else {}),
        })
    moving_parts = sorted(
        part for part, states in states_by_part.items()
        if len(states - {"unknown"}) > 1
    )
    joint_records = []
    for joint in joints or []:
        if not isinstance(joint, dict):
            raise StateRelationError("Each joint must be an object")
        name = joint.get("name")
        parent, child = joint.get("parent"), joint.get("child")
        relation = joint.get("type", joint.get("relation", "fixed"))
        if not isinstance(name, str) or parent not in names or child not in names:
            raise StateRelationError(f"Invalid joint in state tracking: {joint}")
        if relation not in RELATIONS:
            raise StateRelationError(f"Unsupported relation {relation!r}")
        observed_states = sorted(states_by_part.get(child, set()) - {"unknown"})
        joint_records.append({
            "name": name,
            "parent": parent,
            "child": child,
            "relation": relation,
            "observed_states": observed_states,
            "motion_observed": len(observed_states) > 1,
            "evidence_frames": [item["frame_id"] for item in normalized if child in item["part_states"]],
        })
    missing_motion = [
        record["name"] for record in joint_records
        if record["relation"] != "fixed" and not record["motion_observed"]
    ]
    if missing_motion:
        raise StateRelationError(
            "Declared moving relations have no corroborating state change: " + ", ".join(missing_motion)
        )
    return {
        "schema_version": 1,
        "status": "passed",
        "source": state_tracking.get("source"),
        "component": component,
        "observations": normalized,
        "moving_parts": moving_parts,
        "relations": joint_records,
        "limitations": list(state_tracking.get("limitations", [])),
        "scope": "RGB state identity and relative motion evidence only; no calibrated pose or physical parameter estimation",
    }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text())
    result = compile_state_tracking(
        payload, payload.get("parts", []), payload.get("joints", []), payload.get("evidence_ids")
    )
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
