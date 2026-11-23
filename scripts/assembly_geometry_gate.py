"""Validate and solve structural assembly placement before collision export.

The structural mesh compiler owns topology, while this module owns the
relationship between moving assemblies and their support surfaces.  Relations
are declarative so the same checks work for cabinet doors, drawers, knobs,
buttons, caps, and pump heads without object-specific repair scripts.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import trimesh


def _matrix(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (4, 4) or not np.isfinite(result).all():
        raise ValueError("assembly transforms must be finite 4x4 matrices")
    return result


def _translation(vector):
    result = np.eye(4)
    result[:3, 3] = vector
    return result


def _node_world_meshes(scene, structure_to_asset=None):
    """Return each structural node as a mesh in asset coordinates."""
    transform = np.eye(4) if structure_to_asset is None else _matrix(structure_to_asset)
    result = {}
    for node in scene.graph.nodes_geometry:
        local_transform, key = scene.graph.get(node, frame_from="world")
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(transform @ local_transform)
        result[node] = mesh
    return result


def _subtree(scene, root):
    parents = scene.graph.transforms.parents
    nodes = []
    for node in scene.graph.nodes:
        current = node
        while current != "world" and current in parents:
            if current == root:
                nodes.append(node)
                break
            current = parents[current]
    return nodes


def _aggregate(meshes):
    if not meshes:
        raise ValueError("assembly relation references no geometry")
    return trimesh.util.concatenate([mesh.copy() for mesh in meshes])


def align_source_to_structure(config, base):
    """Align source appearance coordinates with the structural asset frame.

    SAM3D outputs and structural proxies often use different origins.  A
    missing origin translation makes colour projection sample an unrelated
    surface even when both meshes have the same scale and orientation.
    """
    structure_path = Path(config.get("structure_mesh", ""))
    source_path = Path(config.get("source_mesh", ""))
    if not structure_path.is_absolute():
        structure_path = (Path(base) / structure_path).resolve()
    if not source_path.is_absolute():
        source_path = (Path(base) / source_path).resolve()
    if not structure_path.is_file() or not source_path.is_file():
        return {"status": "not_applicable", "reason": "source or structure mesh is unavailable"}
    alignment = config.get("appearance_alignment", {})
    if not isinstance(alignment, dict):
        raise ValueError("appearance_alignment must be an object")
    structure = trimesh.load_scene(structure_path, process=False)
    node_meshes = _node_world_meshes(structure, config["structure_to_asset"])
    root_part = next((part for part in config.get("parts", []) if part.get("name") == config.get("root")), None)
    root_nodes = [] if root_part is None else list(root_part.get("structure_nodes", []))
    target_nodes = root_nodes or list(node_meshes)
    if any(node not in node_meshes for node in target_nodes):
        raise ValueError("APPEARANCE_STRUCTURE_ALIGNMENT_ROOT_NODES_MISSING")
    target = _aggregate([node_meshes[node] for node in target_nodes])
    source = trimesh.load_scene(source_path, process=False).to_mesh()
    transform = _matrix(config.get("source_to_asset", np.eye(4).tolist()))
    source.apply_transform(transform)
    target_center = target.bounds.mean(axis=0)
    source_center = source.bounds.mean(axis=0)
    delta = target_center - source_center
    max_shift = float(alignment.get("max_translation_m", max(target.extents.max(), 1e-6)))
    if not np.isfinite(max_shift) or max_shift <= 0:
        raise ValueError("appearance_alignment.max_translation_m must be positive")
    auto_center = bool(alignment.get("auto_center", config.get("topology_source") == "structure_proxy"))
    if np.linalg.norm(delta) > max_shift:
        raise ValueError("APPEARANCE_STRUCTURE_ALIGNMENT_TOO_FAR: source and structure frames disagree")
    if np.linalg.norm(delta) > 1e-6:
        if not auto_center:
            raise ValueError("APPEARANCE_STRUCTURE_ALIGNMENT_REQUIRED: source origin is not aligned")
        transform[:3, 3] += delta
        config["source_to_asset"] = transform.tolist()
        source.apply_translation(delta)
    overlap = []
    for axis in range(3):
        length = min(source.extents[axis], target.extents[axis])
        intersection = max(0.0, min(source.bounds[1, axis], target.bounds[1, axis]) -
                          max(source.bounds[0, axis], target.bounds[0, axis]))
        overlap.append(0.0 if length <= 0 else intersection / length)
    minimum_overlap = float(alignment.get("min_overlap_ratio", 0.35))
    if not np.isfinite(minimum_overlap) or not 0 <= minimum_overlap <= 1:
        raise ValueError("appearance_alignment.min_overlap_ratio must be in [0, 1]")
    if min(overlap) < minimum_overlap:
        raise ValueError("APPEARANCE_STRUCTURE_ALIGNMENT_LOW_OVERLAP: source and structure geometry disagree")
    return {
        "status": "passed",
        "auto_centered": bool(np.linalg.norm(delta) > 1e-6),
        "translation_correction": delta.tolist(),
        "source_center_after": source.bounds.mean(axis=0).tolist(),
        "structure_center": target_center.tolist(),
        "axis_overlap_ratio": overlap,
        "min_overlap_ratio": minimum_overlap,
        "source": str(source_path),
        "structure": str(structure_path),
    }


def _normal(spec, support, container):
    value = spec.get("outward_normal")
    if value is not None:
        normal = np.asarray(value, dtype=float)
        if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-9:
            raise ValueError("outward_normal must be a finite non-zero 3-vector")
        normal /= np.linalg.norm(normal)
    else:
        direction = support.bounding_box.centroid - container.bounding_box.centroid
        if np.linalg.norm(direction) < 1e-9:
            raise ValueError("cannot infer an outward normal from coincident support and container")
        normal = direction / np.linalg.norm(direction)
    return normal


def _relation_nodes(config, scene, relation):
    nodes = set(scene.graph.nodes_geometry)
    support = relation.get("support_node")
    moving = relation.get("moving_node")
    detail = relation.get("detail_node")
    if support not in nodes or moving not in scene.graph.nodes:
        raise ValueError(f"assembly relation {relation.get('name', '<unnamed>')} references missing support or moving node")
    if detail is not None and detail not in nodes:
        raise ValueError(f"assembly relation {relation.get('name', '<unnamed>')} references missing detail node")
    container = list(relation.get("container_nodes", []))
    if not container:
        container_part = relation.get("container_part")
        if container_part:
            part = next((part for part in config.get("parts", []) if part.get("name") == container_part), None)
            if part is None:
                raise ValueError(f"unknown container_part {container_part}")
            container = list(part.get("structure_nodes", []))
    if any(node not in nodes for node in container):
        raise ValueError(f"assembly relation {relation.get('name', '<unnamed>')} references missing container node")
    return support, moving, detail, container


def _signed_extent(mesh, normal):
    values = np.asarray(mesh.vertices, dtype=float) @ normal
    return float(values.min()), float(values.max())


def _apply_scene_translation(scene, root, vector):
    parent = scene.graph.transforms.parents.get(root, "world")
    local = scene.graph.get(root, frame_from=parent)[0]
    scene.graph.update(frame_to=root, frame_from=parent,
                       matrix=_translation(vector) @ local)


def _apply_part_translation(config, moving_node, vector, relation):
    """Move the owning part so exported part meshes follow the scene fix."""
    part_name = relation.get("moving_part")
    if not part_name:
        return
    part = next((part for part in config.get("parts", []) if part.get("name") == part_name), None)
    if part is None:
        raise ValueError(f"unknown moving_part {part_name}")
    transform = _matrix(part["rest_transform"])
    transform[:3, 3] += np.asarray(vector, dtype=float)
    part["rest_transform"] = transform.tolist()


def solve_scene(config, scene, structure_to_asset=None):
    """Validate relation contracts and apply minimal safe translations.

    The returned scene is the authoritative structural scene.  Corrections are
    also recorded in the config so visual part exports and collision geometry
    use the same transforms.  Ambiguous relations fail closed.
    """
    relations = copy.deepcopy(config.get("assembly_relations", []))
    if not relations:
        return scene, {"status": "not_configured", "relations": []}
    report = []
    corrections = {}
    world = _node_world_meshes(scene, structure_to_asset)
    for relation in relations:
        kind = relation.get("kind")
        if kind not in ("front_mounted", "mounted_protrusion"):
            raise ValueError(f"unsupported assembly relation kind {kind}")
        support_name, moving_name, detail_name, container_names = _relation_nodes(config, scene, relation)
        support = world[support_name]
        container = _aggregate([world[node] for node in container_names])
        normal = _normal(relation, support, container)
        support_min, support_max = _signed_extent(support, normal)
        container_min, container_max = _signed_extent(container, normal)
        clearance = float(relation.get("clearance_m", 0.001))
        if not np.isfinite(clearance) or clearance < 0:
            raise ValueError("clearance_m must be a finite non-negative value")
        # A front-mounted relation validates the moving support against its
        # enclosing body. A mounted-protrusion relation validates only the
        # detail's extension beyond that support and must not push the whole
        # support panel farther out.
        shift = max(0.0, container_max + clearance - support_max) if kind == "front_mounted" else 0.0
        auto_correct = bool(relation.get("auto_correct", False))
        if shift > 0 and not auto_correct:
            raise ValueError(
                f"ASSEMBLY_SUPPORT_PENETRATION: {relation.get('name', '<unnamed>')} "
                f"needs {shift:.6g} m outward correction"
            )
        if shift > 0:
            vector = normal * shift
            _apply_scene_translation(scene, moving_name, vector)
            _apply_part_translation(config, moving_name, vector, relation)
            corrections[moving_name] = (
                np.asarray(corrections.get(moving_name, np.zeros(3)), dtype=float) + vector
            ).tolist()
            for node in _subtree(scene, moving_name):
                if node in world:
                    world[node].apply_translation(vector)
            support = world[support_name]
            support_min, support_max = _signed_extent(support, normal)
        detail_metrics = None
        if detail_name is not None:
            detail = world[detail_name]
            detail_min, detail_max = _signed_extent(detail, normal)
            detail_metrics = {
                "detail_min": detail_min,
                "detail_max": detail_max,
                "detail_outward_extension": detail_max - support_max,
                "detail_clearance_ok": detail_max >= support_max + clearance,
            }
            if not detail_metrics["detail_clearance_ok"]:
                raise ValueError(
                    f"ASSEMBLY_DETAIL_IN_SUPPORT: {relation.get('name', '<unnamed>')} "
                    "does not project beyond its support surface"
                )
        report.append({
            "name": relation.get("name", f"relation_{len(report)}"),
            "kind": kind,
            "support_node": support_name,
            "moving_node": moving_name,
            "detail_node": detail_name,
            "container_nodes": container_names,
            "outward_normal": normal.tolist(),
            "clearance_m": clearance,
            "container_front": container_max,
            "support_front": support_max,
            "correction_m": shift,
            "correction_vector": (normal * shift).tolist(),
            "auto_corrected": bool(shift > 0),
            **({"detail": detail_metrics} if detail_metrics is not None else {}),
            "status": "passed",
        })
    return scene, {"status": "passed", "relations": report, "corrections": corrections}


def correction_for_node(config, scene, node):
    """Return accumulated asset-space corrections for a structural node."""
    corrections = config.get("_assembly_corrections", {})
    parents = scene.graph.transforms.parents
    current = node
    result = np.zeros(3, dtype=float)
    while current != "world":
        if current in corrections:
            result += np.asarray(corrections[current], dtype=float)
        current = parents.get(current, "world")
    return result


def apply_scene_corrections(config, scene):
    """Apply recorded moving-assembly translations to an asset-space scene."""
    for root, vector in config.get("_assembly_corrections", {}).items():
        if root not in scene.graph.nodes:
            raise ValueError(f"assembly correction references missing node {root}")
        _apply_scene_translation(scene, root, np.asarray(vector, dtype=float))
    return scene


def prepare(config, base):
    """Solve configured relations and store corrections for all exporters."""
    appearance = align_source_to_structure(config, base)
    relations = config.get("assembly_relations", [])
    if not relations:
        return config, {"status": "not_configured", "relations": [], "corrections": {},
                        "appearance_alignment": appearance}
    structure_path = Path(config.get("structure_mesh", ""))
    if not structure_path.is_absolute():
        structure_path = (Path(base) / structure_path).resolve()
    if not structure_path.is_file():
        raise ValueError("ASSEMBLY_STRUCTURE_SOURCE_REQUIRED: relation checks need structure_mesh")
    scene = trimesh.load_scene(structure_path, process=False)
    scene.apply_transform(_matrix(config["structure_to_asset"]))
    scene, report = solve_scene(config, scene)
    config["_assembly_corrections"] = report.get("corrections", {})
    report["appearance_alignment"] = appearance
    return config, report


def validate_scene(config, scene_path, output=None, structure_to_asset=None):
    scene = trimesh.load_scene(Path(scene_path), process=False)
    scene, report = solve_scene(config, scene, structure_to_asset)
    if output is not None:
        Path(output).write_text(__import__("json").dumps(report, indent=2, ensure_ascii=False) + "\n")
    return scene, report
