"""Compile metric solid geometry, photo textures and exact-solid motion sweeps."""

import itertools

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


def box(bounds):
    lo, hi = bounds
    if np.any(hi <= lo) or not np.isfinite(bounds).all():
        raise ValueError("Expected finite ordered bounds")
    mesh = trimesh.creation.box(extents=hi - lo)
    mesh.apply_translation((lo + hi) / 2)
    return mesh


def part_solid(part, dims, convex=None):
    bounds = np.array(part["bounds"], float) * dims
    lo, hi = bounds
    size, center = hi - lo, (lo + hi) / 2
    if (size <= 0).any():
        raise ValueError("Empty part extent")
    if part["shape"] == "panel":
        mesh = box(bounds)
        if convex is not None:
            convex.append(mesh)
        return mesh
    if part["shape"] == "disc":
        axis = np.asarray(part["axis"])
        height = size[np.argmax(axis)]
        mesh = trimesh.creation.cylinder(
            radius=max(size) / 2, height=height, sections=96
        )
        mesh.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], axis))
        mesh.apply_translation(center)
        if convex is not None:
            convex.append(mesh)
        return mesh
    if part["shape"] == "dial":
        # Separate the rotating back face from the stationary mounting plate.
        # Retain the observed outer face and radial silhouette.
        clearance = min(0.00025, size[2] * 0.05)
        size[2] -= clearance
        center[2] += clearance / 2
        mesh = trimesh.creation.cylinder(radius=1, height=1, sections=48)
        mesh.apply_scale([size[0] / 2, size[1] / 2, size[2]])
        mesh.apply_translation(center)
        if part.get("grip_axis"):
            direction = np.array(part["grip_axis"], dtype=float)
            if (
                direction.shape != (2,)
                or not np.isfinite(direction).all()
                or np.linalg.norm(direction) < 1e-6
            ):
                raise ValueError("Invalid dial grip axis")
            # Low cylindrical base with a raised elongated grip matching its rest orientation.
            mesh.apply_translation(-center)
            mesh.apply_scale([1, 1, 0.62])
            mesh.apply_translation(center - [0, 0, 0.19 * size[2]])
            grip = trimesh.creation.icosphere(subdivisions=2)
            grip.apply_scale(
                [0.47 * min(size[:2]), 0.13 * min(size[:2]), 0.39 * size[2]]
            )
            grip.apply_transform(
                trimesh.transformations.rotation_matrix(
                    np.arctan2(*direction[::-1]), [0, 0, 1]
                )
            )
            grip.apply_translation(center + [0, 0, 0.11 * size[2]])
            if convex is not None:
                convex.extend([mesh, grip])
            mesh = trimesh.boolean.union([mesh, grip], engine="manifold")
        elif convex is not None:
            convex.append(mesh)
        return mesh
    if part["shape"] == "bow":
        # Sweep an elliptical grip between its two facade mounts.
        long = int(size[1] > size[0])
        short = 1 - long
        t = np.linspace(0, np.pi, 45)
        centers = np.tile(center, (len(t), 1))
        centers[:, long] += 0.485 * size[long] * np.cos(t)
        centers[:, 2] = lo[2] + 0.87 * size[2] * np.sin(t)
        normal = np.gradient(centers, axis=0)
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        minor = np.cross(normal, np.eye(3)[short])
        theta = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        ring = (
            centers[:, None]
            + 0.49 * size[short] * np.eye(3)[short] * np.cos(theta)[:, None]
            + 0.126 * size[2] * minor[:, None] * np.sin(theta)[:, None]
        )
        faces = []
        for i in range(len(t) - 1):
            for j in range(len(theta)):
                a = i * len(theta) + j
                b = i * len(theta) + (j + 1) % len(theta)
                faces.extend(
                    [[a, b, a + len(theta)], [b, b + len(theta), a + len(theta)]]
                )
        v = ring.reshape(-1, 3)
        for j in range(1, len(theta) - 1):
            faces.extend(
                [
                    [0, j + 1, j],
                    [
                        len(v) - len(theta),
                        len(v) - len(theta) + j,
                        len(v) - len(theta) + j + 1,
                    ],
                ]
            )
        mesh = trimesh.Trimesh(v, faces)
        mesh.fix_normals()
        if convex is not None:
            convex.extend(
                trimesh.convex.convex_hull(ring[i : i + 2].reshape(-1, 3))
                for i in range(len(ring) - 1)
            )
        return mesh
    raise ValueError(f"Unsupported shape {part['shape']}")


def profiled_housing(dims, parts, cavities, convex):
    """Subtract each convex portion of a measured void; save the complementary solids."""
    import manifold3d as mf
    from scipy.spatial import ConvexHull

    def solid(mesh):
        return mf.Manifold(
            mf.Mesh(
                np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32)
            )
        )

    def triangles(man):
        m = man.to_mesh()
        return trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts, process=True)

    cuts = []
    for c in cavities:
        if "polygon" not in c:
            cuts.append(box(np.asarray(c["bounds"]) * dims))
            continue
        a, b = np.asarray(c["front"]), np.asarray(c["back"])
        polygon = np.array(c["polygon"])
        if len(a) != len(b) or len(a) != len(polygon) or not np.isfinite([a, b]).all():
            raise ValueError("Invalid cavity wall correspondences")
        # A convex level extrusion needs just one cut. Irregular profiles use
        # triangular wedges with a piecewise planar back through measured vertices.
        hull = ConvexHull(polygon)
        if len(hull.vertices) == len(a) and np.allclose(a - b, (a - b)[0]):
            cuts.append(trimesh.convex.convex_hull(np.vstack((a, b))))
        else:
            for face in mf.triangulate([polygon]):
                cuts.append(trimesh.convex.convex_hull(np.vstack((a[face], b[face]))))
    for p in parts:
        if p.get("cutout"):
            lo, hi = np.array(p["bounds"]) * dims
            cuts.append(box([lo - 0.0015, hi + 0.0015]))
    shell = solid(box([np.zeros(3), dims]))
    cells = [shell]
    for cut in cuts:
        cutter = solid(cut)
        # hull.equations gives outward unit normals and signed plane offsets.
        planes = np.unique(ConvexHull(cut.vertices).equations.round(10), axis=0)
        remainder = []
        for cell in cells:
            if (cell ^ cutter).volume() < 1e-13:
                remainder.append(cell)
                continue
            for plane in planes:
                outside, cell = cell.split_by_plane(plane[:3], -plane[3])
                if outside.volume() > 1e-13:
                    remainder.append(outside)
                if cell.is_empty():
                    break
        cells = remainder
    if not cells:
        raise ValueError("Cavity consumed entire housing")
    if convex is not None:
        convex.extend(triangles(c).convex_hull for c in cells)
    return triangles(
        shell - mf.Manifold.batch_boolean([solid(c) for c in cuts], mf.OpType.Add)
    )


def housing_solid(dims, parts, cavities, convex=None):
    if any("polygon" in c for c in cavities):
        return profiled_housing(dims, parts, cavities, convex)
    shell = box([np.zeros(3), dims])
    cutters = [box(np.asarray(c["bounds"]) * dims) for c in cavities]
    for p in parts:
        if p.get("cutout"):
            lo, hi = np.asarray(p["bounds"]) * dims
            # A small clearance around flush panels also removes submillimetre slivers.
            cutters.append(box([lo - 0.0015, hi + 0.0015]))
    if convex is not None:
        cells = [shell.bounds.copy()]
        for cut in cutters:
            remaining = []
            for lower, upper in cells:
                lo = np.maximum(lower, cut.bounds[0])
                hi = np.minimum(upper, cut.bounds[1])
                if np.any(hi <= lo):
                    remaining.append([lower, upper])
                    continue
                lower, upper = lower.copy(), upper.copy()
                for axis in range(3):
                    if lo[axis] > lower[axis] + 1e-7:
                        top = upper.copy()
                        top[axis] = lo[axis]
                        remaining.append([lower.copy(), top])
                    if hi[axis] < upper[axis] - 1e-7:
                        bottom = lower.copy()
                        bottom[axis] = hi[axis]
                        remaining.append([bottom, upper.copy()])
                    lower[axis], upper[axis] = lo[axis], hi[axis]
            cells = remaining
        convex.extend(box(cell) for cell in cells)
    if cutters:
        shell = trimesh.boolean.difference([shell, *cutters], engine="manifold")
    if shell.is_empty or not shell.is_volume:
        raise ValueError("Invalid enclosure after subtracting openings")
    return shell


def pose(joint, q):
    transform = np.eye(4)
    if joint["type"] == "fixed":
        return transform
    axis = np.asarray(joint["axis"])
    if joint["type"] == "prismatic":
        transform[:3, 3] = axis * q
    else:
        rot = Rotation.from_rotvec(axis * q).as_matrix()
        transform[:3, :3] = rot
        origin = np.asarray(joint["origin"])
        transform[:3, 3] = origin - rot @ origin
    return transform


def sweep(solids, joints):
    rows = []
    for j in joints:
        if j["type"] == "fixed":
            continue
        moving = {j["child"]}
        for nested in joints:
            if nested["parent"] in moving:
                moving.add(nested["child"])
        for name in moving:
            for other in sorted(set(solids) - moving):
                volumes = []
                for q in np.linspace(
                    *((0, 2 * np.pi) if j.get("continuous") else j["limits"]), 41
                ):
                    mesh = solids[name].copy()
                    mesh.apply_transform(pose(j, q))
                    overlap = trimesh.boolean.intersection(
                        [mesh, solids[other]], engine="manifold"
                    )
                    volumes.append(max(0.0, float(overlap.volume)))
                threshold = min(solids[name].volume, solids[other].volume) * 0.001
                rows.append(
                    dict(
                        joint=j["name"],
                        moving=name,
                        other=other,
                        samples=41,
                        max_overlap_m3=max(volumes),
                        tolerance_m3=threshold,
                        passed=bool(max(volumes) <= threshold),
                    )
                )
    return dict(
        status="passed" if all(row["passed"] for row in rows) else "failed",
        pairs=rows,
        scope="One joint at a time, others at rest. Relative overlap tolerance 0.1% of smaller solid.",
    )
