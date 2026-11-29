"""Identify separate print/decal surfaces before physics compilation or texture baking."""

import re


def decoration(name, metadata=None):
    """Explicit structural roles take precedence over conventional decal names."""
    metadata = metadata or {}
    role = metadata.get("role") or metadata.get("semantic_role")
    if role:
        return str(role).lower() in {
            "decoration",
            "decorative",
            "decal",
            "label",
            "sticker",
            "texture_only",
        }
    # Match whole object names or a suffix, never a material on a structural mesh.
    text = re.sub(r"[\s.\-]+", "_", str(name).casefold()).strip("_")
    text = re.sub(r"_\d+$", "", text)
    return bool(
        re.search(r"(?:^|_)(?:label|decal|sticker|printed_logo|printed_marking)$", text)
        or text.endswith(("标签", "贴纸", "贴花", "印刷标识"))
    )


def scene_surfaces(scene):
    for node in sorted(scene.graph.nodes_geometry):
        transform, geometry = scene.graph[node]
        mesh = scene.geometry[geometry]
        if not hasattr(mesh, "faces"):
            continue
        parent = scene.graph.transforms.parents.get(node)
        edge = scene.graph.transforms.edge_data.get((parent, node), {})
        meta = dict(mesh.metadata)
        meta.update(edge.get("metadata") or edge.get("extras") or {})
        marked = decoration(node, meta)
        if not marked and not (meta.get("role") or meta.get("semantic_role")):
            marked = decoration(geometry) or (
                meta.get("from_gltf_primitive", False) and decoration(parent)
            )
        mesh = mesh.copy()
        mesh.apply_transform(transform)
        yield node, mesh, marked
