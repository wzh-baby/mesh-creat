"""Describe an existing mesh as one rigid body for the physics pipeline."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path


RIGID_PLAN_MODE = "rigid_mesh"
PHYSICS_PLAN_MODES = ("structure_only", RIGID_PLAN_MODE)


def candidate_bundle(source, cells):
    def checksum(path):
        with Path(path).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(source_visual_sha256=checksum(source),
                components=[dict(path=str(p.resolve()), sha256=checksum(p)) for p in cells])


def rigid_plan(source, *, meters_per_unit=None):
    source = Path(source).resolve()
    if source.suffix.lower() not in {".glb", ".gltf", ".obj", ".stl", ".ply", ".off"}:
        raise ValueError("Rigid physics expects a triangle mesh (GLB, glTF, OBJ, STL, PLY or OFF)")
    if not source.is_file() or source.stat().st_size == 0:
        raise ValueError(f"Missing or empty rigid mesh: {source}")
    frame = {}
    if source.suffix.lower() in {".glb", ".gltf"}:
        frame["up_axis"] = "+Y"
    if meters_per_unit is not None:
        if not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
            raise ValueError("meters_per_unit must be finite and positive")
        frame["meters_per_unit"] = meters_per_unit
    with source.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "schema_version": 1,
        "mode": RIGID_PLAN_MODE,
        "name": source.stem,
        "physics_pending": True,
        "root": "body",
        "assembled_visual": str(source),
        "source_mesh_sha256": checksum,
        "frame": frame,
        "parts": [{
            "name": "body",
            "visual": str(source),
            "rest_transform": [[int(i == j) for j in range(4)] for i in range(4)],
        }],
        "joints": [],
        "collision_policy": "exact_visual_geometry",
    }
