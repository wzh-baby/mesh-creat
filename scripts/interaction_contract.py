#!/usr/bin/env python3
"""Validate and normalize geometry-level interaction contracts.

The contract is the boundary between SAM3D/structure compilation and physics.
It contains only geometry, kinematics, evidence, and tolerances.  Mass,
inertia, friction, and contact parameters remain downstream USDCraft fields.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import trimesh

from rigid_physics_plan import PHYSICS_PLAN_MODES, RIGID_PLAN_MODE


class InteractionContractError(ValueError):
    """Raised when an interactive asset cannot be proven geometrically safe."""


JOINT_TYPES = {"fixed", "revolute", "prismatic", "screw", "thread"}
ACTIVE_TYPES = JOINT_TYPES - {"fixed"}


def _finite(value, name, *, positive=False, nonnegative=False):
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise InteractionContractError(f"{name} must be a finite number")
    value = float(value)
    if positive and value <= 0:
        raise InteractionContractError(f"{name} must be > 0")
    if nonnegative and value < 0:
        raise InteractionContractError(f"{name} must be >= 0")
    return value


def _vector(value, name, *, unit=False):
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise InteractionContractError(f"{name} must be a finite 3-vector")
    norm = float(np.linalg.norm(array))
    if norm < 1e-9:
        raise InteractionContractError(f"{name} must be non-zero")
    if unit and not np.isclose(norm, 1.0, atol=1e-5):
        raise InteractionContractError(f"{name} must be a unit vector")
    return array / norm if unit else array


def _matrix(value, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (4, 4) or not np.isfinite(array).all():
        raise InteractionContractError(f"{name} must be a finite 4x4 matrix")
    if not np.allclose(array[3], [0, 0, 0, 1], atol=1e-6):
        raise InteractionContractError(f"{name} must be a rigid homogeneous matrix")
    rotation = array[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise InteractionContractError(f"{name} rotation must be orthonormal")
    if np.linalg.det(rotation) < 0.99:
        raise InteractionContractError(f"{name} rotation must preserve handedness")
    return array


def _mesh(path, name):
    try:
        mesh = trimesh.load(path, force="mesh", process=False)
    except Exception as exc:  # pragma: no cover - trimesh backend details
        raise InteractionContractError(f"Cannot load mesh for {name}: {exc}") from exc
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise InteractionContractError(f"Mesh for {name} has no faces")
    if not np.isfinite(mesh.vertices).all():
        raise InteractionContractError(f"Mesh for {name} contains non-finite vertices")
    return mesh


def _axis_extents(mesh, origin, axis):
    points = np.asarray(mesh.vertices, dtype=float) - origin
    axial = points @ axis
    radial = np.linalg.norm(points - np.outer(axial, axis), axis=1)
    return float(np.quantile(radial, 0.98)), float(axial.min()), float(axial.max())


def _motion_contract(joint, parent_mesh, child_mesh, parent_transform, child_transform, limits):
    """Validate the geometric envelope of a revolute/prismatic operator.

    This is deliberately dimension-only.  It catches zero travel, empty moving
    parts, and an axis that misses the moving part before USDCraft receives the
    structure contract.  Mass and contact parameters remain downstream.
    """
    name = joint["name"]
    axis = _vector(joint.get("axis"), f"{name}.axis", unit=True)
    origin = np.asarray(joint.get("origin", [0, 0, 0]), dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise InteractionContractError(f"{name}.origin must be a finite 3-vector")
    if limits is not None:
        lower, upper = (_finite(limits[0], f"{name}.limits[0]"), _finite(limits[1], f"{name}.limits[1]"))
        if upper <= lower:
            raise InteractionContractError(f"{name}.limits must have positive range")
    parent_world = trimesh.transform_points(parent_mesh.vertices, parent_transform)
    child_world = trimesh.transform_points(child_mesh.vertices, child_transform)
    if len(child_world) == 0:
        raise InteractionContractError(f"{name}.MOVING_PART_EMPTY: child has no vertices")
    child_relative = child_world - origin
    axial = child_relative @ axis
    radial = np.linalg.norm(child_relative - np.outer(axial, axis), axis=1)
    if not np.isfinite(radial).all() or float(np.max(radial)) < 1e-8:
        raise InteractionContractError(f"{name}.AXIS_MISSES_MOVING_PART: child has no radial extent around axis")
    relation = {
        **({"limits":[lower,upper]} if limits is not None else {"continuous":True}),
        "origin": origin.tolist(),
        "axis": axis.tolist(),
        "moving_axial_range_m": [float(axial.min()), float(axial.max())],
        "moving_radial_extent_m": float(np.quantile(radial, 0.98)),
        "parent_bounds_m": np.asarray([parent_world.min(axis=0), parent_world.max(axis=0)]).tolist(),
        "child_bounds_m": np.asarray([child_world.min(axis=0), child_world.max(axis=0)]).tolist(),
    }
    if joint["type"] == "prismatic":
        travel = upper - lower
        relation["travel_m"] = travel
        relation["swept_axial_range_m"] = [float(axial.min() + lower), float(axial.max() + upper)]
    else:
        if limits is not None:
            relation["angle_range_rad"] = upper - lower
        relation["swept_radius_m"] = float(np.max(radial))
    return relation


def _geometry_checks(plan, base, parts, tolerances):
    checks = []
    meshes = {}
    for part in parts:
        name = part["name"]
        source = (base / part["visual"]).resolve()
        if not source.is_file():
            checks.append({"code": "MISSING_PART_MESH", "part": name, "path": str(source)})
            continue
        try:
            meshes[name] = _mesh(source, name)
        except InteractionContractError as exc:
            checks.append({"code": "INVALID_PART_MESH", "part": name, "reason": str(exc)})
    return checks, meshes


def _thread_contract(joint, parent_mesh, child_mesh, tolerances):
    interface = joint.get("interface")
    if not isinstance(interface, dict):
        raise InteractionContractError(
            "SCREW_INTERFACE_UNDERCONSTRAINED: interface requires male/female radii, clearance, and pitch"
        )
    pitch = _finite(joint.get("pitch_m"), "pitch_m", positive=True)
    turns = _finite(interface.get("turns"), "interface.turns", positive=True)
    ridge = _finite(interface.get("ridge_height_m", pitch * 0.22), "ridge_height_m", positive=True)
    male = _finite(interface.get("male_radius_m"), "male_radius_m", positive=True)
    female = _finite(interface.get("female_radius_m"), "female_radius_m", positive=True)
    clearance = _finite(interface.get("clearance_m", tolerances["minimum_clearance_m"]), "clearance_m", nonnegative=True)
    if male + ridge + clearance > female + 1e-9:
        raise InteractionContractError(
            "THREAD_DIAMETER_MISMATCH: male radius plus ridge and clearance exceeds female radius"
        )
    height = interface.get("engagement_height_m", pitch * turns)
    height = _finite(height, "engagement_height_m", positive=True)
    if height + 1e-9 < pitch * turns:
        raise InteractionContractError("THREAD_TURN_HEIGHT_MISMATCH: engagement height is shorter than pitch times turns")
    axis = _vector(joint["axis"], "joint.axis", unit=True)
    origin = np.asarray(joint.get("origin", [0, 0, 0]), dtype=float)
    parent_radius, pmin, pmax = _axis_extents(parent_mesh, origin, axis)
    child_radius, cmin, cmax = _axis_extents(child_mesh, origin, axis)
    if male > max(parent_radius, child_radius) * 1.25 or female > max(parent_radius, child_radius) * 1.25:
        raise InteractionContractError("THREAD_INTERFACE_OUTSIDE_MESH: declared mating radius is outside part geometry")
    return {
        "type": "screw",
        "axis": axis.tolist(),
        "origin": origin.tolist(),
        "pitch_m": pitch,
        "turns": turns,
        "ridge_height_m": ridge,
        "male_radius_m": male,
        "female_radius_m": female,
        "clearance_m": clearance,
        "engagement_height_m": height,
        "observed_parent_radius_m": parent_radius,
        "observed_child_radius_m": child_radius,
        "observed_axial_ranges_m": [[pmin, pmax], [cmin, cmax]],
    }


def _derive_thread_interface(plan, joint, parent_mesh, child_mesh, tolerances):
    """Derive mating dimensions from compiled thread features when present.

    This is the automatic path used by SAM3D structure plans.  A task-specific
    script may still provide ``joint.interface`` explicitly, but the common
    case only needs paired feature hypotheses and the observed part surfaces.
    """
    features = plan.get("features", [])
    if not isinstance(features, list):
        return None
    parent, child, name = joint["parent"], joint["child"], joint["name"]
    matched = []
    for feature in features:
        if not isinstance(feature, dict) or feature.get("kind") not in {"thread", "screw"}:
            continue
        mate = feature.get("mate_part", feature.get("other_part"))
        if feature.get("pair_id") == name or (
            {feature.get("part"), mate} == {parent, child}
        ):
            matched.append(feature)
    if not matched:
        return None
    male = next((f for f in matched if f.get("mode", "male") == "male"), None)
    female = next((f for f in matched if f.get("mode") == "female"), None)
    axis = _vector(joint["axis"], "joint.axis", unit=True)
    origin = np.asarray(joint.get("origin", [0, 0, 0]), dtype=float)
    parent_radius, _, _ = _axis_extents(parent_mesh, origin, axis)
    child_radius, _, _ = _axis_extents(child_mesh, origin, axis)
    pitch = joint.get("pitch_m") or (male or female or {}).get("pitch_m")
    if pitch is None:
        return None
    pitch = _finite(pitch, "pitch_m", positive=True)
    turns = joint.get("turns") or (male or female or {}).get("turns")
    if turns is None:
        host_range = (male or female or {}).get("host_axis_range_m")
        if isinstance(host_range, (list, tuple)) and len(host_range) == 2:
            turns = abs(float(host_range[1]) - float(host_range[0])) / pitch
    if turns is None:
        return None
    turns = _finite(turns, "turns", positive=True)
    ridge = (male or female or {}).get("ridge_height_m", pitch * 0.22)
    clearance = (male or female or {}).get("clearance_m", tolerances["minimum_clearance_m"])
    male_radius = (male or {}).get("radius_m")
    if male_radius is None:
        male_radius = min(parent_radius, child_radius) * 0.9
    female_radius = (female or {}).get("host_radius_m")
    if female_radius is None:
        female_radius = (female or {}).get("radius_m")
    if female_radius is None:
        female_radius = max(parent_radius, child_radius) * 0.95
    return {
        "turns": turns,
        "male_radius_m": male_radius,
        "female_radius_m": female_radius,
        "ridge_height_m": ridge,
        "clearance_m": clearance,
        "engagement_height_m": pitch * turns,
        "derived_from_features": [f.get("id") for f in matched],
    }


def _promote_feature_relations(plan, joints):
    """Promote unpaired declarative features to kinematic relations.

    This keeps object-specific scripts out of the final stage.  A feature is
    promoted only when it names a mating part; standalone buttons/knobs remain
    geometry candidates until an actual movable part is present.
    """
    existing = {(j.get("parent"), j.get("child")) for j in joints if isinstance(j, dict)}
    existing |= {(b, a) for a, b in list(existing)}
    root = plan.get("root")
    parts = {part.get("name") for part in plan.get("parts", [])}
    promoted = [dict(j) if isinstance(j,dict) else j for j in joints]
    for feature in plan.get("features", []) or []:
        if not isinstance(feature, dict) or feature.get("kind") not in {"thread", "screw", "hinge", "slider", "guide", "button", "rocker", "knob"}:
            continue
        part = feature.get("part")
        mate = feature.get("mate_part", feature.get("other_part"))
        if feature["kind"]=="knob" and (part,mate) in existing:
            for j in promoted:
                if {j["parent"],j["child"]}=={part,mate} and j["type"]=="revolute":
                    j["continuous"]=True
                    for key in ("limits", "range", "lower", "upper"):
                        j.pop(key, None)
        if part not in parts or mate not in parts or part == mate or (part, mate) in existing:
            continue
        if root == part:
            parent, child = part, mate
        else:
            parent, child = mate, part
        kind = feature["kind"]
        relation_type = {
            "thread": "screw", "screw": "screw", "hinge": "revolute",
            "slider": "prismatic", "guide": "prismatic", "button": feature.get("motion_type", "prismatic"),
            "rocker": "revolute", "knob": "revolute",
        }[kind]
        joint = {
            "name": feature.get("pair_id") or f"{parent}_{child}_{kind}",
            "parent": parent,
            "child": child,
            "type": relation_type,
            "axis": feature.get("axis", [0, 0, 1]),
            "origin": feature.get("origin", [0, 0, 0]),
            "evidence": feature.get("evidence", []),
            "source": "feature_auto_promotion",
        }
        if kind=="knob":
            owner = next(p for p in plan["parts"] if p["name"] == part)
            transform = np.asarray(owner.get("rest_transform", np.eye(4)), dtype=float)
            joint["axis"] = (transform[:3,:3] @ np.asarray(joint["axis"])).tolist()
            joint["origin"] = trimesh.transform_points([joint["origin"]],transform)[0].tolist()
            joint["joint_frame"] = "asset"
            joint["continuous"]=True
        elif relation_type == "screw":
            joint["pitch_m"] = feature.get("pitch_m")
            joint["turns"] = feature.get("turns")
        else:
            travel = feature.get("travel_m", feature.get("stroke_m"))
            limits = feature.get("limits", feature.get("range"))
            if limits is None and travel is not None:
                limits = [0.0, travel]
            if limits is not None:
                joint["limits"] = limits
        promoted.append(joint)
        existing.add((parent, child)); existing.add((child, parent))
    return promoted


def _relation_evidence(plan, joint):
    evidence = joint.get("evidence")
    if evidence:
        return evidence
    values = []
    for feature in plan.get("features", []) or []:
        if not isinstance(feature, dict):
            continue
        if feature.get("pair_id") != joint.get("name"):
            continue
        item = feature.get("evidence", [])
        if isinstance(item, list):
            values.extend(item)
        elif item:
            values.append(item)
    return list(dict.fromkeys(values))


def normalize_contract(plan, base, *, tolerances=None):
    """Validate a structure plan and return a normalized interaction contract.

    The returned object is deterministic and suitable for collision compilation,
    MuJoCo validation, and the physics-only USDCraft handoff.
    """
    if not isinstance(plan, dict) or plan.get("mode") not in PHYSICS_PLAN_MODES:
        raise InteractionContractError("PHYSICS_PLAN_REQUIRED: expected structure_only or rigid_mesh")
    parts = plan.get("parts")
    if not isinstance(parts, list) or not parts:
        raise InteractionContractError("NO_PARTS: structure plan has no parts")
    if plan["mode"] == RIGID_PLAN_MODE and (len(parts) != 1 or plan.get("joints") != [] or plan.get("features")):
        raise InteractionContractError("RIGID_PLAN_INVALID: expected one rigid body and zero joint declarations")
    names = [part.get("name") for part in parts]
    if len(set(names)) != len(names) or any(not isinstance(name, str) or not name for name in names):
        raise InteractionContractError("INVALID_PART_GRAPH: parts require unique names")
    tolerances = {
        "minimum_clearance_m": 0.0005,
        "maximum_penetration_m": 0.001,
        "axis_angle_deg": 2.0,
        **(plan.get("interaction_tolerances") or {}),
        **(tolerances or {}),
    }
    for key in tolerances:
        _finite(tolerances[key], f"interaction_tolerances.{key}", nonnegative=True)
    checks, meshes = _geometry_checks(plan, base, parts, tolerances)
    part_transforms = {
        part["name"]: np.asarray(part.get("rest_transform", np.eye(4)), dtype=float)
        for part in parts
    }
    collision_policy = plan.get("collision_policy", "exact_visual_geometry")
    if collision_policy != "exact_visual_geometry":
        checks.append({
            "code": "NON_EXACT_COLLISION_POLICY",
            "reason": "Interactive structure plans must use the exact visual part geometry for collision",
            "policy": collision_policy,
        })
    joints = _promote_feature_relations(plan, plan.get("joints", []))
    if not isinstance(joints, list):
        raise InteractionContractError("INVALID_JOINTS: joints must be a list")
    seen_children = set()
    normalized = []
    for joint in joints:
        if not isinstance(joint, dict):
            checks.append({"code": "INVALID_JOINT", "reason": "joint must be an object"})
            continue
        name = joint.get("name")
        parent, child = joint.get("parent"), joint.get("child")
        kind = joint.get("type", joint.get("relation", "fixed"))
        if not isinstance(name, str) or not name:
            checks.append({"code": "INVALID_JOINT", "reason": "joint needs a name"})
            continue
        if parent not in names or child not in names or parent == child or child in seen_children:
            checks.append({"code": "INVALID_PART_GRAPH", "joint": name, "parent": parent, "child": child})
            continue
        seen_children.add(child)
        if kind not in JOINT_TYPES:
            checks.append({"code": "UNSUPPORTED_RELATION", "joint": name, "type": kind})
            continue
        if kind != "fixed":
            evidence = _relation_evidence(plan, joint)
            if not evidence:
                checks.append({"code": "MISSING_RELATION_EVIDENCE", "joint": name})
            try:
                axis = _vector(joint.get("axis"), f"{name}.axis", unit=True)
            except InteractionContractError as exc:
                checks.append({"code": "INVALID_JOINT_AXIS", "joint": name, "reason": str(exc)})
                axis = None
            relation = {"name": name, "parent": parent, "child": child, "type": kind, "evidence": evidence or [], "source": joint.get("source", "explicit_joint")}
            if joint.get("joint_frame") == "asset":
                relation["joint_frame"] = "asset"
            if axis is not None:
                relation["axis"] = axis.tolist()
            if "origin" in joint:
                relation["origin"] = np.asarray(joint["origin"], dtype=float).tolist()
            if kind in {"screw", "thread"} and parent in meshes and child in meshes and axis is not None:
                try:
                    enriched = dict(joint)
                    if "interface" not in enriched:
                        inferred = _derive_thread_interface(plan, joint, meshes[parent], meshes[child], tolerances)
                        if inferred is not None:
                            enriched["interface"] = inferred
                    relation.update(_thread_contract(enriched, meshes[parent], meshes[child], tolerances))
                except InteractionContractError as exc:
                    checks.append({"code": str(exc).split(":", 1)[0], "joint": name, "reason": str(exc)})
            elif kind in {"revolute", "prismatic"}:
                limits = joint.get("limits", joint.get("range"))
                continuous = joint.get("continuous", False)
                if continuous and (kind != "revolute" or limits is not None or any(k in joint for k in ("lower", "upper"))):
                    checks.append({"code":"INVALID_CONTINUOUS_JOINT","joint":name})
                elif not continuous and (not isinstance(limits,(list,tuple)) or len(limits)!=2):
                    checks.append({"code": "MISSING_MOTION_LIMITS", "joint": name})
                else:
                    try:
                        if parent not in meshes or child not in meshes:
                            if continuous:
                                relation["continuous"] = True
                            else:
                                relation["limits"] = [_finite(limits[0], f"{name}.limits[0]"), _finite(limits[1], f"{name}.limits[1]")]
                            normalized.append(relation)
                            continue
                        relation.update(_motion_contract(
                            {**joint, "name": name, "type": kind},
                            meshes[parent], meshes[child],
                            part_transforms[parent],
                            part_transforms[child],
                            limits,
                        ))
                    except InteractionContractError as exc:
                        checks.append({"code": str(exc).split(":", 1)[0], "joint": name, "reason": str(exc)})
            normalized.append(relation)
        else:
            normalized.append({"name": name, "parent": parent, "child": child, "type": "fixed", "evidence": joint.get("evidence", [])})
    root = plan.get("root") or names[0]
    if root not in names:
        checks.append({"code": "INVALID_PART_GRAPH", "reason": f"unknown root part {root!r}"})
    else:
        parents = {relation["child"]: relation["parent"] for relation in normalized if relation["child"] != root}
        for name in names:
            if name == root:
                continue
            seen = set()
            node = name
            while node != root:
                if node in seen or node not in parents:
                    checks.append({"code": "DISCONNECTED_PART_GRAPH", "part": name, "root": root})
                    break
                seen.add(node)
                node = parents[node]
    if len(checks):
        raise InteractionContractError(json.dumps({"code": "INTERACTION_CONTRACT_FAILED", "checks": checks}, ensure_ascii=False))
    return {
        "schema_version": 1,
        "status": "passed",
        "root": plan.get("root"),
        "parts": [{"name": p["name"], "visual": p["visual"]} for p in parts],
        "relations": normalized,
        "tolerances": tolerances,
        "source_mode": RIGID_PLAN_MODE if plan["mode"] == RIGID_PLAN_MODE else "sam3d_visual_plus_parameterized_interface",
        "collision_policy": "exact_visual_geometry",
        "physics_scope": "USDCraft estimates mass, inertia, friction, and contact parameters downstream",
    }


def load_and_normalize(path, *, tolerances=None):
    path = Path(path).resolve()
    return normalize_contract(json.loads(path.read_text()), path.parent, tolerances=tolerances)

