#!/usr/bin/env python3
"""Compile collision meshes from the exact structure-only part surfaces.

The ``geometry_aligned`` mode preserves each part's vertices, faces,
coordinate frame, and envelope.  It prevents a stale collision proxy from a
previous reconstruction from being paired with a newer visual mesh.  Convex
envelopes are deliberately unavailable in the interactive path because they
fill cavities and erase interface detail.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mesh_digest(mesh) -> str:
    hasher = hashlib.sha256()
    hasher.update(np.ascontiguousarray(mesh.vertices, dtype=np.float64).tobytes())
    hasher.update(np.ascontiguousarray(mesh.faces, dtype=np.int64).tobytes())
    return hasher.hexdigest()


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _write_exact_obj(mesh: trimesh.Trimesh, destination: Path):
    """Write an OBJ without changing the source mesh topology.

    ``Trimesh.export`` is allowed to merge or reorder data depending on the
    source visual format.  Collision compilation needs a format-independent
    path, so this writer emits the already-loaded vertex and face arrays in
    their original order with enough precision for a byte-stable geometry
    digest after the file is loaded again.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# exact collision export from source visual mesh\n")
        for vertex in np.asarray(mesh.vertices, dtype=np.float64):
            handle.write("v %.17g %.17g %.17g\n" % tuple(vertex))
        for face in np.asarray(mesh.faces, dtype=np.int64):
            a, b, c = (int(index) + 1 for index in face)
            handle.write(f"f {a} {b} {c}\n")


def _load_collision(source_visual: trimesh.Trimesh, destination: Path):
    _write_exact_obj(source_visual, destination)
    return trimesh.load(destination, force="mesh", process=False)


def compile_collision(structure_plan: Path, output: Path, mode: str = "geometry_aligned"):
    structure_plan = Path(structure_plan).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    plan = json.loads(structure_plan.read_text())
    if plan.get("mode") != "structure_only":
        raise ValueError("collision compilation requires a structure-only plan")
    parts = plan.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("structure plan has no parts")
    if mode != "geometry_aligned":
        raise ValueError("Only geometry_aligned collision compilation is supported")

    output.mkdir(parents=True)
    records = []
    for part in parts:
        name = part["name"]
        source = (structure_plan.parent / part["visual"]).resolve()
        if not source.is_file():
            raise ValueError(f"Missing visual mesh for {name}: {source}")
        visual = trimesh.load(source, force="mesh", process=False)
        if not len(visual.faces) or not np.isfinite(visual.vertices).all():
            raise ValueError(f"Invalid visual mesh for {name}")
        destination = output / "parts" / name / "collision.obj"
        collision = _load_collision(visual, destination)
        source_geometry_hash = mesh_digest(visual)
        collision_geometry_hash = mesh_digest(collision)
        geometry_hash_matches = source_geometry_hash == collision_geometry_hash
        if mode == "geometry_aligned" and not geometry_hash_matches:
            raise ValueError(
                f"Exact collision export changed geometry for {name}. "
                "The collision mesh must have identical vertices and faces."
            )
        visual_bounds = np.asarray(visual.bounds, dtype=float)
        collision_bounds = np.asarray(collision.bounds, dtype=float)
        records.append({
            "name": name,
            "source_visual": str(source),
            "source_visual_sha256": digest(source),
            "collision": str(destination.relative_to(output)),
            "collision_sha256": digest(destination),
            "source_geometry_sha256": source_geometry_hash,
            "collision_geometry_sha256": collision_geometry_hash,
            "geometry_hash_matches": geometry_hash_matches,
            "collision_source": "source_visual_mesh",
            "added_geometry": [],
            "vertices": int(len(collision.vertices)),
            "faces": int(len(collision.faces)),
            "source_vertices": int(len(visual.vertices)),
            "source_faces": int(len(visual.faces)),
            "source_bounds": visual_bounds.tolist(),
            "collision_bounds": collision_bounds.tolist(),
            "max_abs_bound_delta_m": float(np.max(np.abs(collision_bounds - visual_bounds))),
            "watertight": bool(collision.is_watertight),
            "source_watertight": bool(visual.is_watertight),
        })
    result = {
        "schema_version": 1,
        "mode": mode,
        "source_structure_plan": str(structure_plan),
        "source_structure_plan_sha256": digest(structure_plan),
        "parts": records,
        "geometry_alignment": "exact source visual geometry, including vertices and faces",
        "physics_scope": "collision geometry only; no mass, inertia, friction, or joint estimation",
    }
    write_json(output / "collision_plan.json", result)
    write_json(output / "manifest.json", {
        "status": "collision_ready",
        "mode": mode,
        "part_count": len(records),
        "source_structure_plan_sha256": digest(structure_plan),
    })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure_plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("geometry_aligned",), default="geometry_aligned")
    args = parser.parse_args()
    print(compile_collision(args.structure_plan, args.output, args.mode))


if __name__ == "__main__":
    main()
