#!/usr/bin/env python3
"""Run a MuJoCo motion and collision gate for a normalized interaction plan."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from interaction_contract import InteractionContractError, load_and_normalize


def _relative_transform(parent, child):
    from scipy.spatial.transform import Rotation

    import numpy as np

    p = np.asarray(parent, dtype=float)
    c = np.asarray(child, dtype=float)
    r = np.linalg.inv(p) @ c
    return r[:3, 3], Rotation.from_matrix(r[:3, :3]).as_euler("xyz")


def build_xml(structure_plan, contract, collision_root, xml_path):
    """Create a validation-only scene using the compiled per-part collisions."""
    import xml.etree.ElementTree as ET

    collision_root = Path(collision_root).resolve()
    transforms = {
        part["name"]: np.asarray(part["rest_transform"], dtype=float)
        for part in structure_plan["parts"]
    }
    parts = {part["name"]: part for part in structure_plan["parts"]}
    relations = {relation["child"]: relation for relation in contract["relations"]}
    root_name = structure_plan.get("root") or structure_plan["parts"][0]["name"]

    mujoco = ET.Element("mujoco", model="interaction_validation")
    ET.SubElement(mujoco, "compiler", angle="radian", meshdir=str(collision_root))
    ET.SubElement(mujoco, "option", gravity="0 0 0", timestep="0.002", integrator="implicitfast")
    asset = ET.SubElement(mujoco, "asset")
    for name in parts:
        path = collision_root / "parts" / name / "collision.obj"
        if not path.is_file():
            raise InteractionContractError(f"MISSING_COLLISION_MESH: {path}")
        ET.SubElement(asset, "mesh", name=f"mesh_{name}", file=f"parts/{name}/collision.obj")

    worldbody = ET.SubElement(mujoco, "worldbody")
    joints_for_actuation = []

    def add_body(parent, name):
        if name == root_name:
            body = ET.SubElement(parent, "body", name=name)
        else:
            parent_name = relations[name]["parent"]
            pos, euler = _relative_transform(transforms[parent_name], transforms[name])
            body = ET.SubElement(
                parent,
                "body",
                name=name,
                pos=" ".join(f"{v:.9g}" for v in pos),
                euler=" ".join(f"{v:.9g}" for v in euler),
            )
            relation = relations[name]
            kind = relation["type"]
            if kind in {"revolute", "prismatic", "screw", "thread"}:
                if kind in {"screw", "thread"}:
                    limits = [0.0, float(relation["turns"]) * 2.0 * math.pi]
                    joint_specs = [
                        (f"{relation['name']}_rotation", "hinge", limits),
                        (f"{relation['name']}_translation", "slide", [0.0, float(relation["engagement_height_m"])]),
                    ]
                else:
                    limits = relation.get("limits", [-math.pi, math.pi])
                    joint_type = "hinge" if kind == "revolute" else "slide"
                    joint_specs = [(relation["name"], joint_type, limits)]
                for joint_name, joint_type, limits in joint_specs:
                    axis = relation.get("axis", [0, 0, 1])
                    joint = ET.SubElement(
                        body,
                        "joint",
                        name=joint_name,
                        type=joint_type,
                        axis=" ".join(f"{v:.9g}" for v in axis),
                        limited="true",
                        range=" ".join(f"{float(v):.9g}" for v in limits),
                        damping="2",
                    )
                    joints_for_actuation.append((joint_name, joint_type, limits, relation))
        ET.SubElement(body, "geom", name=f"collision_{name}", type="mesh", mesh=f"mesh_{name}", contype="1", conaffinity="1", density="500")
        for child, relation in relations.items():
            if relation["parent"] == name:
                add_body(body, child)

    add_body(worldbody, root_name)
    # A mating pair is driven by its relation.  Exact visual surfaces can
    # occupy the shared interface envelope at the seated pose, so counting
    # parent-child contacts as penetration would reject a geometrically exact
    # collision mesh for the wrong reason.  Contacts against other bodies stay
    # enabled and continue to gate the swept motion.
    contact = ET.SubElement(mujoco, "contact")
    for relation in relations.values():
        if relation["type"] in {"revolute", "prismatic", "screw", "thread"}:
            ET.SubElement(contact, "exclude", body1=relation["parent"], body2=relation["child"])
    actuator = ET.SubElement(mujoco, "actuator")
    for joint_name, _, limits, _ in joints_for_actuation:
        ET.SubElement(
            actuator,
            "position",
            name=f"drive_{joint_name}",
            joint=joint_name,
            kp="80",
            dampratio="1",
            ctrlrange=" ".join(f"{float(v):.9g}" for v in limits),
            ctrllimited="true",
        )
    xml_path = Path(xml_path)
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(mujoco).write(xml_path, encoding="unicode")
    return joints_for_actuation


def _run_simulation(xml_path, contract, output, *, steps=1200):
    try:
        import mujoco
    except Exception as exc:
        report = {"status": "failed", "code": "MUJOCO_RUNTIME_MISSING", "reason": str(exc)}
        Path(output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        return report

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    initial = data.qpos.copy()
    min_distance = float("inf")
    max_contacts = 0
    finite = True
    for step in range(steps):
        phase = min(1.0, step / max(1, steps - 1))
        for index in range(model.nu):
            # Position actuators are ordered with the generated joints.  A
            # half sine gives a commanded forward motion without teleporting.
            lo, hi = model.actuator_ctrlrange[index]
            data.ctrl[index] = lo + (hi - lo) * (0.5 - 0.5 * math.cos(math.pi * phase))
        mujoco.mj_step(model, data)
        finite &= bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
        max_contacts = max(max_contacts, int(data.ncon))
        if data.ncon:
            min_distance = min(min_distance, min(float(data.contact[i].dist) for i in range(data.ncon)))
    displacement = float(np.max(np.abs(data.qpos - initial))) if len(data.qpos) else 0.0
    tolerance = float(contract["tolerances"]["maximum_penetration_m"])
    penetration = max(0.0, -min_distance) if math.isfinite(min_distance) else 0.0
    checks = [
        {"name": "finite_state", "passed": finite},
        {"name": "motion_observed", "passed": displacement > 1e-6, "displacement_m": displacement},
        {"name": "contact_penetration", "passed": penetration <= tolerance, "maximum_penetration_m": penetration, "limit_m": tolerance},
    ]
    def joint_value(name):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            return None
        return float(data.qpos[model.jnt_qposadr[joint_id]])

    for relation in contract["relations"]:
        if relation["type"] in {"screw", "thread"}:
            theta = joint_value(f"{relation['name']}_rotation")
            lift = joint_value(f"{relation['name']}_translation")
            if theta is None or lift is None:
                checks.append({"name": f"{relation['name']}_joint_pair", "passed": False, "code": "SCREW_JOINT_PAIR_MISSING"})
                continue
            expected_lift = relation["pitch_m"] * theta / (2.0 * math.pi)
            residual = abs(lift - expected_lift)
            residual_limit = max(relation["clearance_m"], relation["pitch_m"] * 0.15)
            checks.append({
                "name": f"{relation['name']}_pitch_relation",
                "passed": residual <= residual_limit,
                "rotation_rad": theta,
                "lift_m": lift,
                "expected_lift_m": expected_lift,
                "residual_m": residual,
                "limit_m": residual_limit,
            })
            checks.append({
                "name": f"{relation['name']}_separation",
                "passed": abs(lift) >= relation["engagement_height_m"] * 0.5,
                "lift_m": lift,
                "required_m": relation["engagement_height_m"] * 0.5,
            })
    status = "passed" if all(check["passed"] for check in checks) else "failed"
    report = {
        "status": status,
        "engine": "mujoco",
        "model": Path(xml_path).name,
        "steps": steps,
        "checks": checks,
        "maximum_contacts": max_contacts,
        "minimum_contact_distance_m": None if not math.isfinite(min_distance) else min_distance,
    }
    Path(output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def validate(structure_plan_path, collision_root, output, *, steps=1200):
    structure_plan_path = Path(structure_plan_path).resolve()
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        structure_plan = json.loads(structure_plan_path.read_text())
        contract = load_and_normalize(structure_plan_path)
        xml_path = output.with_suffix(".xml")
        build_xml(structure_plan, contract, collision_root, xml_path)
        return _run_simulation(xml_path, contract, output, steps=steps)
    except (InteractionContractError, KeyError, ValueError, OSError) as exc:
        report = {"status": "failed", "code": "INTERACTION_VALIDATION_ERROR", "reason": str(exc)}
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure_plan", type=Path)
    parser.add_argument("collision_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    args = parser.parse_args()
    report = validate(args.structure_plan, args.collision_root, args.output, steps=args.steps)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["status"] == "passed" else 2)


if __name__ == "__main__":
    main()

