"""Dimensionless, deterministic clearance checks for observed raised panel grips.

No episode IDs, world axes, handle dimensions or hand sizes are assumed. The
panel's oriented bounds define a local frame. Both visible geometry and convex
runtime collision pieces must leave a continuous grasping gap beneath the bar.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

from observe_articulation import digest
from validate_hinges import origin_transform


def matches(element, part_id):
    name = element.get("name", "")
    return name == part_id or name.startswith(part_id + "__")


def mesh_for(element, root):
    import numpy as np
    import trimesh

    shape = element.find("geometry")[0]
    if shape.tag == "mesh":
        mesh = trimesh.load_scene(
            root / shape.get("filename"), process=False
        ).to_geometry()
        if not mesh.is_watertight:
            # OBJ and glTF can split a single position at normal or UV seams.
            # Recover topology using exact positions without filling any holes.
            vertices, indices = np.unique(mesh.vertices, axis=0, return_inverse=True)
            mesh = trimesh.Trimesh(
                vertices=vertices, faces=indices[mesh.faces], process=False
            )
        mesh.vertices *= np.fromstring(shape.get("scale", "1 1 1"), sep=" ")
    elif shape.tag == "box":
        mesh = trimesh.creation.box(extents=np.fromstring(shape.get("size"), sep=" "))
    elif shape.tag == "cylinder":
        mesh = trimesh.creation.cylinder(
            radius=float(shape.get("radius")),
            height=float(shape.get("length")),
            sections=48,
        )
    elif shape.tag == "sphere":
        mesh = trimesh.creation.icosphere(
            radius=float(shape.get("radius")), subdivisions=3
        )
    else:
        raise ValueError(f"Unsupported functional geometry: {shape.tag}")
    mesh.apply_transform(origin_transform(element.find("origin")))
    return mesh


def occupied(meshes, points):
    import numpy as np

    result = np.zeros(len(points), dtype=bool)
    for mesh in meshes:
        bounds = mesh.bounds
        candidates = np.flatnonzero(
            ~result
            & np.all(points > bounds[0], axis=1)
            & np.all(points < bounds[1], axis=1)
        )
        if len(candidates):
            if not mesh.is_watertight:
                raise ValueError(
                    "Cannot prove clearance against a non-watertight surface"
                )
            result[candidates] = mesh.contains(points[candidates])
    return result


def probe_grip(link, grip_id, support_id, root, tag):
    import numpy as np

    items = [(element, mesh_for(element, root)) for element in link.findall(tag)]
    supports = [mesh for element, mesh in items if matches(element, support_id)]
    grips = [mesh for element, mesh in items if matches(element, grip_id)]
    if not supports or not grips:
        raise ValueError(f"Missing {tag} grip/support geometry")
    support = max(supports, key=lambda mesh: float(np.prod(mesh.extents)))
    to_panel = np.linalg.inv(support.bounding_box_oriented.primitive.transform)
    for _, mesh in items:
        mesh.apply_transform(to_panel)
    support_bounds = support.bounds
    normal = int(np.argmin(support.extents))
    if support.extents[normal] > np.median(support.extents) * 0.25:
        raise ValueError(
            "Support is not sufficiently panel-like for this clearance check"
        )
    grip_bounds = np.array(
        [
            np.min([m.bounds[0] for m in grips], axis=0),
            np.max([m.bounds[1] for m in grips], axis=0),
        ]
    )
    extent = grip_bounds[1] - grip_bounds[0]
    tangent_axes = [i for i in range(3) if i != normal]
    length_axis = max(tangent_axes, key=lambda i: extent[i])
    width_axis = next(i for i in tangent_axes if i != length_axis)
    positive = grip_bounds[1, normal] - support_bounds[1, normal]
    negative = support_bounds[0, normal] - grip_bounds[0, normal]
    sign = 1 if positive >= negative else -1
    face = support_bounds[1 if sign > 0 else 0, normal]
    reach = max(positive, negative)
    if reach <= max(support.extents) * 1e-7:
        raise ValueError("Grip does not project beyond its support")

    # Central half of the bar, three lateral rays, each sampled from the panel
    # towards the grip's outer surface. A solid flush bar has no free interval.
    lengths = np.linspace(*grip_bounds[:, length_axis], 17)[4:13]
    widths = np.mean(grip_bounds[:, width_axis]) + extent[width_axis] * np.array(
        [-0.12, 0, 0.12]
    )
    fractions = np.linspace(0.02, 0.98, 65)
    points = np.zeros((len(lengths), len(widths), len(fractions), 3))
    points[..., normal] = face + sign * reach * fractions
    points[..., length_axis] = lengths[:, None, None]
    points[..., width_axis] = widths[None, :, None]
    # MuJoCo interprets each mesh collider as convex. Preserve separate pieces;
    # convexifying the whole grip would incorrectly fill its intended opening.
    all_meshes = [mesh.convex_hull if tag == "collision" else mesh for _, mesh in items]
    grip_meshes = [mesh.convex_hull if tag == "collision" else mesh for mesh in grips]
    blocked = occupied(all_meshes, points.reshape(-1, 3)).reshape(points.shape[:-1])
    grip_hits = occupied(grip_meshes, points.reshape(-1, 3)).reshape(points.shape[:-1])
    gap_fraction = np.zeros(blocked.shape[:-1])
    # A mounting plate may precede the void. Require a continuous free interval
    # terminated by the grip, rather than requiring the panel face itself bare.
    for index in np.ndindex(gap_fraction.shape):
        start = None
        for depth, hit in enumerate(blocked[index]):
            if not hit and start is None:
                start = depth
            elif hit and start is not None:
                if grip_hits[index][depth]:
                    gap_fraction[index] = max(
                        gap_fraction[index], fractions[depth] - fractions[start]
                    )
                start = None
    clear = gap_fraction >= 0.10

    # A sloped foot can connect the support and bar without following one
    # straight ray. Check connected occupied samples at each end separately.
    from scipy.ndimage import label

    end_connections = []
    depths = np.linspace(0.02, 0.85, 25)
    across = np.linspace(*grip_bounds[:, width_axis], 11)[1:-1]
    for start, stop in ((0.01, 0.35), (0.65, 0.99)):
        along = grip_bounds[0, length_axis] + extent[length_axis] * np.linspace(
            start, stop, 25
        )
        samples = np.empty((len(along), len(across), len(depths), 3))
        samples[..., normal] = face + sign * reach * depths
        samples[..., length_axis] = along[:, None, None]
        samples[..., width_axis] = across[None, :, None]
        hits = occupied(grip_meshes, samples.reshape(-1, 3)).reshape(samples.shape[:-1])
        components, _ = label(hits, structure=np.ones((3, 3, 3), dtype=bool))
        touching_support = set(components[..., 0].flat) - {0}
        touching_bar = set(components[..., -1].flat) - {0}
        end_connections.append(bool(touching_support & touching_bar))
    fraction_clear = float(clear.mean())
    return {
        "ok": fraction_clear >= 0.80 and all(end_connections),
        "clear_probe_fraction": fraction_clear,
        "minimum_gap_model_units": float((gap_fraction[clear] * reach).min())
        if clear.any()
        else 0.0,
        "handle_projection_model_units": float(reach),
        "end_connections": end_connections,
        "panel_normal_axis": normal,
        "panel_normal_sign": sign,
        "rule": "27 central rays; >=80% need >=10% projection clearance, outboard grip, and two end connections",
    }


def validate_functional_geometry(urdf, requirements, observation):
    urdf = Path(urdf)
    robot = ET.parse(urdf).getroot()
    parts = {part["id"]: part for part in observation["inventory"]["parts"]}
    checks = []
    for item in requirements["assessments"]:
        if item["kind"] != "raised_panel_grip":
            continue
        link_name = parts[item["part_id"]]["attachment"]
        link = robot.find(f"./link[@name='{link_name}']")
        result = {
            "part_id": item["part_id"],
            "support_part_id": item["support_part_id"],
            "attachment": link_name,
        }
        for tag in ("visual", "collision"):
            try:
                if link is None:
                    raise ValueError("Missing attached link")
                result[tag] = probe_grip(
                    link, item["part_id"], item["support_part_id"], urdf.parent, tag
                )
            except (ValueError, OSError, IndexError) as error:
                result[tag] = {"ok": False, "error": str(error)}
        result["ok"] = result["visual"]["ok"] and result["collision"]["ok"]
        checks.append(result)
    return {
        "ok": all(check["ok"] for check in checks),
        "checks": checks,
        "urdf_sha256": digest(urdf),
        "mesh_sha256": {
            mesh.get("filename"): digest(urdf.parent / mesh.get("filename"))
            for mesh in robot.findall(".//geometry/mesh")
        },
        "scope": "Relative empty-space topology for raised panel grips; no metric hand fit or contact dynamics validation",
    }
