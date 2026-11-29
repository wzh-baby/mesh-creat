"""Expand caster features into passive swivel and wheel bearings in asset coordinates."""

import numpy as np


def vector(raw):
    v = np.asarray(raw, dtype=float)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError("A caster anchor or axis must be a finite 3-vector")
    return v


def expand_casters(plan):
    parts = {p["name"] for p in plan["parts"]}
    joints = list(plan.get("joints", []))
    for feature in plan.get("features", []):
        if feature.get("kind") != "caster_assembly":
            continue
        base, fork, wheel = (feature[k] for k in ("base", "fork", "wheel"))
        if len({base, fork, wheel}) != 3 or not {base, fork, wheel} <= parts:
            raise ValueError(
                "Each caster needs distinct existing base, fork and wheel parts"
            )
        up, axle = (vector(feature[k]) for k in ("swivel_axis", "rolling_axis"))
        if (
            not all(np.isclose(np.linalg.norm(v), 1) for v in (up, axle))
            or abs(up @ axle) > 0.03
        ):
            raise ValueError(
                "Caster axes must be unit vectors perpendicular to one another"
            )
        pivot, center = (vector(feature[k]) for k in ("pivot", "center"))
        if abs((center - pivot) @ np.cross(up, axle)) < 1e-5:
            raise ValueError(
                "A trailing caster requires displacement along the rolling direction"
            )
        for parent, child, axis, origin, suffix in (
            (base, fork, up, pivot, "swivel"),
            (fork, wheel, axle, center, "roll"),
        ):
            name = f"{feature['id']}_{suffix}"
            joint = dict(
                name=name,
                type="revolute",
                parent=parent,
                child=child,
                continuous=True,
                axis=axis.tolist(),
                origin=origin.tolist(),
            )
            conflicts = [j for j in joints if j["name"] == name or j["child"] == child]
            if conflicts and (len(conflicts) != 1 or any(conflicts[0].get(k) != v for k, v in joint.items())):
                raise ValueError(f"Conflicting joint for {child}")
            if not conflicts:
                joints.append(joint)
    return {**plan, "joints": joints}
