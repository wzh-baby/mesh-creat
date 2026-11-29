#!/usr/bin/env python3
"""Check URDF articulation and sample hinge kinematics (metres and radians).

This is a structural/kinematic check, not a collision or dynamics simulation.
USDCraft's own reconstruction-validate remains the authoritative artifact gate.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def numbers(value, count, label):
    try:
        result = [float(v) for v in value.split()]
    except (AttributeError, ValueError) as exc:
        raise ValueError(f"{label}: expected {count} finite numbers") from exc
    if len(result) != count or not all(math.isfinite(v) for v in result):
        raise ValueError(f"{label}: expected {count} finite numbers")
    return result


def identity():
    return [[float(i == j) for j in range(4)] for i in range(4)]


def multiply(a, b):
    return [
        [sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)
    ]


def rotation(axis, angle):
    x, y, z = axis
    c, s, d = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    result = identity()
    result[:3] = [
        [c + x * x * d, x * y * d - z * s, x * z * d + y * s, 0.0],
        [y * x * d + z * s, c + y * y * d, y * z * d - x * s, 0.0],
        [z * x * d - y * s, z * y * d + x * s, c + z * z * d, 0.0],
    ]
    return result


def origin_transform(element):
    attrs = element.attrib if element is not None else {}
    xyz = numbers(attrs.get("xyz", "0 0 0"), 3, "origin xyz")
    roll, pitch, yaw = numbers(attrs.get("rpy", "0 0 0"), 3, "origin rpy")
    result = multiply(
        multiply(rotation([0, 0, 1], yaw), rotation([0, 1, 0], pitch)),
        rotation([1, 0, 0], roll),
    )
    for i in range(3):
        result[i][3] = xyz[i]
    return result


def validate_urdf(path, *, min_hinges=1, required_joints=()):
    path = Path(path).resolve()
    errors, warnings = [], []
    report = {
        "ok": False,
        "units": {"length": "m", "angle": "rad"},
        "errors": errors,
        "warnings": warnings,
        "hinges": [],
        "scope": "URDF structure and forward kinematics; no collision/dynamics or real-data accuracy check",
    }
    try:
        robot = ET.parse(path).getroot()
        if robot.tag != "robot":
            raise ValueError("Expected a URDF robot root")
        links = {}
        for link in robot.findall("link"):
            name = link.get("name")
            if not name or name in links:
                raise ValueError(f"Missing or duplicate link name: {name}")
            links[name] = link
        if not links:
            raise ValueError("No links")
        # Exported bundles must contain every local mesh they reference.
        for mesh in robot.findall(".//mesh"):
            filename = mesh.get("filename", "")
            target = (path.parent / filename).resolve()
            if (
                not filename
                or "://" in filename
                or not target.is_relative_to(path.parent)
            ):
                raise ValueError(f"Non-portable mesh reference: {filename}")
            if not target.is_file():
                raise ValueError(f"Missing mesh: {filename}")
            if "scale" in mesh.attrib and any(
                v <= 0 for v in numbers(mesh.get("scale"), 3, "mesh scale")
            ):
                raise ValueError(f"Mesh scale must be positive: {filename}")
        joints, children, parents = {}, {}, {}
        for element in robot.findall("joint"):
            name, kind = element.get("name"), element.get("type")
            if not name or name in joints:
                raise ValueError(f"Missing or duplicate joint name: {name}")
            if kind not in {"fixed", "revolute", "continuous", "prismatic"}:
                raise ValueError(f"{name}: unsupported joint type {kind}")
            parent_el, child_el = element.find("parent"), element.find("child")
            parent = parent_el.get("link") if parent_el is not None else None
            child = child_el.get("link") if child_el is not None else None
            if parent not in links or child not in links or parent == child:
                raise ValueError(f"{name}: invalid parent/child links")
            if child in parents:
                raise ValueError(f"{child}: multiple parent joints")
            parents[child] = name
            children.setdefault(parent, []).append(name)
            joint = {
                "name": name,
                "type": kind,
                "parent": parent,
                "child": child,
                "origin": origin_transform(element.find("origin")),
            }
            if kind != "fixed":
                axis_el = element.find("axis")
                axis = numbers(
                    axis_el.get("xyz", "1 0 0") if axis_el is not None else "1 0 0",
                    3,
                    f"{name} axis",
                )
                norm = math.sqrt(sum(v * v for v in axis))
                if norm < 1e-12:
                    raise ValueError(f"{name}: zero joint axis")
                if abs(norm - 1) > 1e-5:
                    raise ValueError(f"{name}: joint axis must be unit length")
                joint["axis"] = [v / norm for v in axis]
                limit = element.find("limit")
                if limit is None and kind != "continuous":
                    raise ValueError(f"{name}: missing limits")
                for field in (("effort", "velocity") if limit is not None else ()):
                    value = numbers(limit.get(field), 1, f"{name} {field}")[0]
                    if value <= 0:
                        raise ValueError(f"{name}: {field} must be positive")
                if kind == "continuous":
                    if limit is not None and any(k in limit.attrib for k in ("lower", "upper")):
                        raise ValueError(f"{name}: continuous joint cannot have angular stops")
                else:
                    joint["lower"] = numbers(limit.get("lower"), 1, f"{name} lower")[0]
                    joint["upper"] = numbers(limit.get("upper"), 1, f"{name} upper")[0]
                    if joint["lower"] >= joint["upper"]:
                        raise ValueError(
                            f"{name}: lower limit must be below upper limit"
                        )
                if kind != "continuous" and not joint["lower"] <= 0 <= joint["upper"]:
                    warnings.append(
                        f"{name}: zero pose is outside limits; kinematic baseline clamps to nearest limit"
                    )
            joints[name] = joint
        roots = set(links) - set(parents)
        if len(roots) != 1:
            raise ValueError(f"Expected one root link; found {sorted(roots)}")
        root = next(iter(roots))
        order, visited, queue = [], {root}, [root]
        for parent in queue:
            for name in children.get(parent, []):
                child = joints[name]["child"]
                if child in visited:
                    raise ValueError("Joint graph contains a cycle")
                visited.add(child)
                order.append(name)
                queue.append(child)
        if visited != set(links):
            raise ValueError("Joint graph contains a disconnected cycle")
        report.update(root_link=root, link_count=len(links), joint_count=len(joints))
        hinges = [j for j in joints.values() if j["type"] in ("revolute", "continuous")]
        if len(hinges) < min_hinges:
            errors.append(
                f"Expected at least {min_hinges} revolute hinges; found {len(hinges)}"
            )
        missing = set(required_joints) - set(joints)
        if missing:
            errors.append(f"Required joints missing: {sorted(missing)}")
        # Moving links and their fixed descendants must carry physical geometry and mass.
        moving = set()
        for name in order:
            joint = joints[name]
            if joint["type"] != "fixed" or joint["parent"] in moving:
                moving.add(joint["child"])
        for name in sorted(moving):
            link = links[name]
            mass = link.find("inertial/mass")
            if mass is None or numbers(mass.get("value"), 1, f"{name} mass")[0] <= 0:
                errors.append(f"{name}: moving link needs positive mass")
            if (
                link.find("visual/geometry") is None
                or link.find("collision/geometry") is None
            ):
                errors.append(
                    f"{name}: moving link needs visual and collision geometry"
                )

        def poses(overrides):
            world = {root: identity()}
            pivots = {}
            for name in order:
                joint = joints[name]
                frame = multiply(world[joint["parent"]], joint["origin"])
                pivots[name] = frame
                motion = identity()
                if joint["type"] != "fixed":
                    q = overrides.get(name, max(joint.get("lower", 0), min(0, joint.get("upper", 0))))
                    if joint["type"] == "prismatic":
                        for i in range(3):
                            motion[i][3] = joint["axis"][i] * q
                    else:
                        motion = rotation(joint["axis"], q)
                world[joint["child"]] = multiply(frame, motion)
            return world, pivots

        _, baseline = poses({})
        for joint in hinges:
            frame = baseline[joint["name"]]
            continuous = joint["type"] == "continuous"
            lo, hi = (-math.pi, math.pi) if continuous else (joint["lower"], joint["upper"])
            report["hinges"].append(
                {
                    "name": joint["name"],
                    "parent": joint["parent"],
                    "child": joint["child"],
                    "axis_joint": joint["axis"],
                    "limits_rad": None if continuous else [lo, hi],
                    "limits_deg": None if continuous else [math.degrees(lo), math.degrees(hi)],
                    "pivot_root_m": [frame[i][3] for i in range(3)],
                    "axis_root": [
                        sum(frame[i][k] * joint["axis"][k] for k in range(3))
                        for i in range(3)
                    ],
                    "samples": [
                        {
                            "angle_rad": q,
                            "child_to_root": poses({joint["name"]: q})[0][
                                joint["child"]
                            ],
                        }
                        for q in (lo, (lo + hi) / 2, hi)
                    ],
                }
            )
    except (OSError, ET.ParseError, ValueError) as exc:
        errors.append(str(exc))
    report["ok"] = not errors
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", type=Path)
    parser.add_argument("--min-hinges", type=int, default=1)
    parser.add_argument("--required-joint", action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.min_hinges < 0:
        parser.error("--min-hinges must be non-negative")
    result = validate_urdf(
        args.urdf, min_hinges=args.min_hinges, required_joints=args.required_joint
    )
    encoded = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n")
    print(encoded)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
