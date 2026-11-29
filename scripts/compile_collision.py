#!/usr/bin/env python3
"""Compile source-aligned surfaces and adaptive simulator collision components."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import trimesh

from rigid_physics_plan import PHYSICS_PLAN_MODES


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mesh_digest(mesh) -> str:
    hasher = hashlib.sha256()
    hasher.update(np.ascontiguousarray(mesh.vertices, dtype=np.float64).tobytes())
    hasher.update(np.ascontiguousarray(mesh.faces, dtype=np.int64).tobytes())
    return hasher.hexdigest()


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _write_exact_obj(mesh: trimesh.Trimesh, destination: Path, *, adaptive=False):
    """Write an OBJ without changing the source mesh topology.

    ``Trimesh.export`` is allowed to merge or reorder data depending on the
    source visual format.  Collision compilation needs a format-independent
    path, so this writer emits the already-loaded vertex and face arrays in
    their original order with enough precision for a byte-stable geometry
    digest after the file is loaded again.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# adaptive collision mesh\n" if adaptive else "# exact collision export from source visual mesh\n")
        for vertex in np.asarray(mesh.vertices, dtype=np.float64):
            handle.write("v %.17g %.17g %.17g\n" % tuple(vertex))
        for face in np.asarray(mesh.faces, dtype=np.int64):
            a, b, c = (int(index) + 1 for index in face)
            handle.write(f"f {a} {b} {c}\n")


def _load_collision(source_visual: trimesh.Trimesh, destination: Path):
    _write_exact_obj(source_visual, destination)
    return trimesh.load(destination, force="mesh", process=False)


def _geometry_source(plan, part, visual_path):
    """UV seams may duplicate vertices but cannot change a contact surface."""
    if not part.get("collision_reference"):
        return visual_path
    from visual_roles import scene_surfaces
    reference = (plan.parent / part["collision_reference"]).resolve()
    if visual_path == reference:
        return visual_path
    original = list(scene_surfaces(trimesh.load_scene(reference, process=False)))
    textured = list(scene_surfaces(trimesh.load_scene(visual_path, process=False)))
    if len(original) != len(textured):
        raise ValueError(f"Photo bake changed collision parts of {part['name']}")
    for (name, mesh, decal), (other, updated, role) in zip(original, textured):
        if ((len(original) > 1 and name != other) or decal != role or
            mesh.triangles.shape != updated.triangles.shape or
            not np.allclose(mesh.triangles, updated.triangles, rtol=1e-6, atol=1e-7)):
            raise ValueError(f"Photo bake changed collision triangles of {name}")
    return reference


def collision_inputs(plan, part, source, visual):
    """Accept optional geometry hints only for their verified final surface."""
    hints = part.get("collision_candidates")
    if hints:
        if hints["source_visual_sha256"] != digest(source):
            return [], "final_mesh_changed"
        components = hints["components"]
    elif part.get("convex_components"):
        # Older structure plans describe candidates without source fingerprints.
        components = [{"path": path} for path in part["convex_components"]]
    else:
        return [], "final_mesh"
    cells, paths = [], []
    for item in components:
        path = plan.parent / item["path"]
        if not path.is_file() or ("sha256" in item and digest(path) != item["sha256"]):
            return [], "candidate_changed"
        try:
            mesh = trimesh.load(path, force="mesh")
            if not mesh.is_volume or not mesh.is_convex:
                return [], "invalid_candidate"
        except (ValueError, OSError, IndexError):
            return [], "invalid_candidate"
        cells.append(mesh)
        paths.append(str(path))
    if not cells:
        return [], "empty_candidates"
    combined = trimesh.util.concatenate(cells)
    tolerance = max(np.max(visual.extents) * 0.01, 1e-7)
    if not np.allclose(combined.bounds, visual.bounds, rtol=0, atol=tolerance):
        return [], "candidate_bounds_mismatch"
    # Test projected coverage, including visible openings, in all three principal views.
    import cv2
    for axes in ([0, 1], [0, 2], [1, 2]):
        masks = []
        for mesh in (visual, combined):
            xy = (mesh.vertices[:, axes] - visual.bounds[0, axes]) / np.maximum(visual.extents[axes], tolerance)
            vertices = np.rint(2 + xy * 188).astype(np.int32)
            mask = np.zeros((193, 193), np.uint8)
            for triangle in vertices[mesh.faces]:
                cv2.fillConvexPoly(mask, triangle, 1)
            masks.append(mask)
        if np.count_nonzero(masks[0] ^ masks[1]) > 0.03 * np.count_nonzero(masks[0] | masks[1]):
            return [], "candidate_silhouette_mismatch"
    # Silhouettes alone cannot distinguish an open cup from a capped cup.
    for axis in range(3):
        cross = [i for i in range(3) if i != axis]
        uv = np.linspace(0.025, 0.975, 13)
        uv = np.stack(np.meshgrid(uv, uv), axis=-1).reshape(-1, 2)
        for sign in (-1, 1):
            origins = np.tile(visual.bounds[0], (len(uv), 1))
            origins[:, cross] += uv * visual.extents[cross]
            origins[:, axis] = visual.bounds[int(sign < 0), axis] - sign * tolerance * 2
            directions = np.zeros_like(origins)
            directions[:, axis] = sign
            depths = []
            for mesh in (visual, combined):
                locations, rays, _ = mesh.ray.intersects_location(origins, directions, multiple_hits=False)
                depth = np.full(len(uv), np.inf)
                depth[rays] = np.abs(locations[:, axis] - origins[rays, axis])
                depths.append(depth)
            hit = np.isfinite(depths[0]) & np.isfinite(depths[1])
            if np.any(np.abs(depths[0][hit] - depths[1][hit]) > tolerance * 2):
                return [], "candidate_depth_mismatch"
    return paths, "verified_geometry_candidates"


def compile_collision(structure_plan: Path, output: Path, mode: str = "adaptive", *, cache=None):
    structure_plan = Path(structure_plan).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    plan = json.loads(structure_plan.read_text())
    if plan.get("mode") not in PHYSICS_PLAN_MODES:
        raise ValueError("collision compilation requires a structure or rigid mesh physics plan")
    parts = plan.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("structure plan has no parts")
    if mode not in ("geometry_aligned", "adaptive"):
        raise ValueError(f"Unsupported collision compilation mode: {mode}")
    if mode == "adaptive":
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temp:
            staging = Path(temp) / "collision"
            compile_adaptive(structure_plan, plan, staging, cache)
            staging.rename(output)
        return output

    output.mkdir(parents=True)
    records = []
    for part in parts:
        name = part["name"]
        source = (structure_plan.parent / part["visual"]).resolve()
        if not source.is_file():
            raise ValueError(f"Missing visual mesh for {name}: {source}")
        geometry_source = _geometry_source(structure_plan, part, source)
        visual = trimesh.load(geometry_source, force="mesh", process=False)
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
        paths, origin = collision_inputs(structure_plan, part, geometry_source, visual)
        for index, item in enumerate(paths):
            component = trimesh.load((structure_plan.parent/item).resolve(),force="mesh")
            if not component.is_convex or not component.is_volume:
                raise ValueError(f"Invalid convex collision component {item}")
            _write_exact_obj(component, destination.parent/f"convex-{index:03d}.obj")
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
            "convex_component_count": len(paths),
            "component_source": origin,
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


def compile_adaptive(plan_path, plan, output, cache):
    from adaptive_collision import optimize
    from visual_roles import decoration, scene_surfaces

    scale = float(plan.get("frame", {}).get("meters_per_unit", 1))
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    cache = cache or os.environ.get("COLLISION_CACHE_DIR") or cache_home / "mesh-creat/collision"
    records = []
    for part in plan["parts"]:
        name = part["name"]
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid collision part name: {name}")
        source = (plan_path.parent / part["visual"]).resolve()
        excluded = []
        inputs = []
        geometry_source = _geometry_source(plan_path, part, source)
        scene = trimesh.load(geometry_source, force="scene", process=False)
        if part.get("collision_candidates") or part.get("convex_components"):
            visual = trimesh.util.concatenate([mesh for _, mesh, decorative in scene_surfaces(scene) if not decorative])
        else:
            visual = None
        authored, origin = collision_inputs(plan_path, part, geometry_source, visual)
        if authored:
            # The visual may still need baking when the supplied colliders
            # already omit the decal. Respect explicit roles on matching nodes.
            roles = {group: marked for group, _, marked in scene_surfaces(scene)}
            excluded.extend(group for group, marked in roles.items() if marked)
            for path in authored:
                group = Path(path).stem
                if roles.get(group, decoration(group)):
                    if group not in excluded:
                        excluded.append(group)
                    continue
                inputs.append((group, trimesh.load(plan_path.parent / path, force="mesh")))
        else:
            for group, mesh, decorative in scene_surfaces(scene):
                if decorative:
                    excluded.append(group)
                else:
                    inputs.append((group, mesh))
        clearances = [j.get("clearance_m", j.get("interface", {}).get("clearance_m", .0005)) for j in plan.get("joints", [])
                      if name in (j.get("parent"), j.get("child"))]
        clearances.append(plan.get("interaction_tolerances", {}).get("minimum_clearance_m"))
        clearance = min((v for v in clearances if v is not None and v > 0), default=None)
        folder = output / "parts" / name
        components, groups, combined = [], [], []
        for group, mesh in inputs:
            hulls, stats = optimize(mesh, scale, clearance, convex=bool(authored), cache=cache,
                                    contact_regions=part.get("contact_regions", ()))
            for hull in hulls:
                target = folder / f"convex-{len(components):03d}.obj"
                _write_exact_obj(hull, target, adaptive=True)
                combined.append(hull)
                components.append(dict(path=str(target.relative_to(output)), sha256=digest(target),
                                       group=group, faces=len(hull.faces), vertices=len(hull.vertices)))
            groups.append(dict(group=group, **stats))
        if not combined:
            raise ValueError(f"No collision geometry for {name}")
        target = folder / "collision.obj"
        assembled = trimesh.util.concatenate(combined)
        _write_exact_obj(assembled, target, adaptive=True)
        records.append(dict(name=name, source_visual=str(source), source_visual_sha256=digest(source),
                            collision=str(target.relative_to(output)), collision_sha256=digest(target),
                            convex_component_count=len(combined), components=components, groups=groups,
                            component_source=origin, texture_only=excluded,
                            faces=len(assembled.faces), vertices=len(assembled.vertices)))
    report = dict(schema_version=2, mode="adaptive", source_structure_plan=str(plan_path),
                  source_structure_plan_sha256=digest(plan_path), meters_per_unit=scale)
    write_json(output / "collision_plan.json", dict(report, parts=records))
    write_json(output / "manifest.json", dict(report, status="collision_ready", part_count=len(records)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure_plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("adaptive", "geometry_aligned"), default="adaptive")
    args = parser.parse_args()
    print(compile_collision(args.structure_plan, args.output, args.mode))


if __name__ == "__main__":
    main()
