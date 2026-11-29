"""Metric, tolerance-based simplification of collision surfaces and convex proxies."""

from __future__ import annotations

import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import manifold3d
import numpy as np
import trimesh
from scipy.spatial import ConvexHull


def solid(mesh):
    return manifold3d.Manifold(
        manifold3d.Mesh64(
            np.asarray(mesh.vertices, dtype=np.float64).copy(),
            np.asarray(mesh.faces, dtype=np.uint64).copy(),
        )
    )


def as_mesh(model):
    data = model.to_mesh64()
    return trimesh.Trimesh(data.vert_properties[:, :3], data.tri_verts, process=False)


def budget(mesh, scale, clearance):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("meters_per_unit must be positive and finite")
    ordinary = min(float(np.linalg.norm(mesh.extents)) * 0.0025, 0.0005 / scale)
    contact = ordinary / 4
    if clearance is not None and clearance > 0:
        contact = min(contact, clearance * 0.1 / scale)
    return ordinary, contact


def radial_errors(points, candidate):
    """Upper bound on directed distance to a convex solid, attained at a vertex.

    Intersect each ray from an interior point with the candidate's halfspaces.
    The radial segment ends on the candidate and bounds the nearest distance.
    Convexity extends the vertex bound to the entire source polytope.
    """
    center = np.asarray(candidate.vertices).mean(axis=0)
    hull = ConvexHull(candidate.vertices - center)
    planes = hull.equations
    scaled_normals = planes[:, :3] / -planes[:, 3, None]
    errors = np.empty(len(points))
    facets = np.empty(len(points), dtype=int)
    batch = max(1, 500000 // len(planes))
    for start in range(0, len(points), batch):
        rays = points[start : start + batch] - center
        dots = np.einsum("ij,kj->ik", rays, scaled_normals)
        nearest = dots.argmax(axis=1)
        ratios = dots[np.arange(len(rays)), nearest]
        end = start + len(rays)
        facets[start:end] = nearest
        errors[start:end] = np.linalg.norm(rays, axis=1) * (
            1 - 1 / np.maximum(1.0, ratios)
        )
    return errors, facets


def simplify_hull(mesh, tolerance, ordinary=None, contact_regions=()):
    hull = mesh.convex_hull
    if len(hull.faces) <= 32:
        return hull, 0.0, 0.0
    # Retain exact support points. Add the worst recessed point on each
    # failing facet until the entire source hull satisfies the distance bound.
    points = np.asarray(hull.vertices)
    # Extremal bands are candidate support/contact patches for every axis.
    # Explicit regions are AABBs in the component's part-local source frame.
    limits = np.full(len(points), ordinary if ordinary is not None else tolerance)
    band = np.maximum(hull.extents * 0.025, tolerance)
    sensitive = np.any(
        (points <= hull.bounds[0] + band) | (points >= hull.bounds[1] - band), axis=1
    )
    # Coherent changes in surface normals require extra support vertices at
    # sharp rims and edges. Coplanar tessellation has zero dihedral angle.
    creases = hull.face_adjacency_angles > np.deg2rad(15)
    sensitive[hull.face_adjacency_edges[creases].ravel()] = True
    for bounds in contact_regions:
        box = np.asarray(bounds, dtype=float)
        if box.shape != (2, 3) or not np.isfinite(box).all() or np.any(box[0] > box[1]):
            raise ValueError("contact_regions must contain finite ordered XYZ bounds")
        lo, hi = box
        sensitive |= np.all(
            (points >= lo - tolerance) & (points <= hi + tolerance), axis=1
        )
    limits[sensitive] = tolerance
    axes = np.array(
        [
            [a, b, c]
            for a in (-1, 0, 1)
            for b in (-1, 0, 1)
            for c in (-1, 0, 1)
            if a or b or c
        ],
        dtype=float,
    )
    selected = np.unique((points @ axes.T).argmax(axis=0))
    if np.linalg.matrix_rank(points[selected] - points[selected[0]]) < 3:
        return hull, 0.0, 0.0
    while len(selected) < len(points):
        candidate = trimesh.convex.convex_hull(points[selected])
        errors, facets = radial_errors(points, candidate)
        if np.all(errors <= limits):
            return (
                candidate,
                float(errors.max()),
                float(errors[sensitive].max(initial=0)),
            )
        failing = np.flatnonzero(errors > limits)
        order = failing[np.argsort(-errors[failing], kind="stable")]
        _, first = np.unique(facets[order], return_index=True)
        expanded = np.union1d(selected, order[first])
        if len(expanded) == len(selected):
            break
        selected = expanded
    return hull, 0.0, 0.0


def single_hull_cover(model, tolerance):
    """Certify a convex cover by containment of its contracted interior.

    Every hull point maps into the contracted copy within the distance budget.
    When the entire copy is in the original solid this also bounds outward
    error inside recesses, without stochastic sampling of the contact surface.
    """
    hull = model.hull()
    if hull.status() != manifold3d.Error.NoError or hull.is_empty():
        return None
    points = hull.to_mesh64().vert_properties[:, :3]
    center = points.mean(axis=0)
    radius = np.linalg.norm(points - center, axis=1).max()
    if radius <= tolerance:
        return None
    factor = 1 - tolerance / radius
    if hull.volume() * factor**3 > model.volume():
        return None
    inner = hull.translate(-center).scale(factor).translate(center)
    outside = inner - model
    if outside.status() == manifold3d.Error.NoError and outside.is_empty():
        return as_mesh(hull)
    return None


def closed_proxies(mesh, contact, stats, scale, strict):
    """Partition at a recessed face until each convex cover fits the surface.

    Plane clipping on the manifold retains both halves, including cavities.
    The sampled recess test includes triangle interiors and all vertices.
    """
    if mesh.is_convex:
        yield mesh
        return
    original = solid(mesh)
    if original.is_empty() or original.volume() <= 0:
        raise ValueError("invalid solid for convex decomposition")
    if original.num_tri() > 512 and original.genus() == 0 and len(original.decompose()) == 1:
        cover = single_hull_cover(original, contact * .5)
        if cover is not None:
            stats.update(decomposition="bounded_single_hull", cover_outward_bound_m=contact * .5 * scale)
            yield cover
            return
    reduced = original.simplify(contact * 0.25)
    if reduced.is_empty() or reduced.genus() != original.genus():
        reduced = original
    # For complex source meshes retain the rigid exporter's bounded CoACD
    # representation. Its decomposition is the collision reference. Enforcing
    # visual-surface error on this unrelated stage can turn a thin shell into
    # thousands of new rigid contact shapes. Audit the source-volume mismatch
    # independently from the certified error of subsequent hull reduction.
    if reduced.num_tri() > 512 and not strict:
        import coacd

        surface = as_mesh(reduced)
        extent = max(surface.extents)
        origin = surface.bounds.mean(axis=0)
        coacd.set_log_level("off")
        parts = coacd.run_coacd(
            coacd.Mesh((surface.vertices - origin) / extent, surface.faces),
            threshold=0.05,
            max_convex_hull=32,
            preprocess_mode="off",
            resolution=1500,
            mcts_nodes=10,
            mcts_iterations=40,
            decimate=False,
            seed=0,
        )
        if not parts:
            raise ValueError("Convex decomposition returned no collision components")
        hulls = [
            trimesh.convex.convex_hull(vertices * extent + origin)
            for vertices, _ in parts
        ]
        union = manifold3d.Manifold.batch_boolean(
            [solid(h) for h in hulls], manifold3d.OpType.Add
        )
        stats.update(
            decomposition="coacd",
            pre_decomposition_faces=reduced.num_tri(),
            source_extra_volume_m3=max(0.0, (union - original).volume()) * scale**3,
            source_missing_volume_m3=max(0.0, (original - union).volume()) * scale**3,
        )
        yield from hulls
        return
    shells = reduced.decompose()
    # A negative shell bounds an enclosed cavity and must stay with its solid.
    pending = shells if all(s.volume() > 0 for s in shells) else [reduced]
    while pending:
        part = pending.pop()
        surface = as_mesh(part)
        native_hull = part.hull()
        if native_hull.is_empty() or native_hull.num_vert() < 4:
            raise ValueError("Contact component has no three-dimensional hull")
        hull = as_mesh(native_hull)
        if surface.is_convex:
            yield hull
            continue
        planes = ConvexHull(hull.vertices).equations
        samples = np.vstack((surface.triangles_center, surface.vertices))
        # A quick check of only the closest triangle normals can overestimate
        # recesses. Evaluate all hull planes before accepting a convex cover.
        depths = np.empty(len(samples))
        batch = max(1, 1000000 // len(planes))
        for i in range(0, len(samples), batch):
            depths[i : i + batch] = -(
                samples[i : i + batch] @ planes[:, :3].T + planes[:, 3]
            ).max(axis=1)
        if depths.max() <= contact * 0.25 and part.genus() == 0:
            # A thin U-shaped sheet can pass a plane-depth test while its hull
            # bridges a large empty gap. Test the entire added solid as well.
            kernel = manifold3d.Manifold.cube([contact / 4] * 3, True)
            if (native_hull - part.minkowski_sum(kernel)).is_empty():
                yield hull
                continue
        # Prefer balanced cuts which remove the most empty space. Cutting an
        # arbitrary triangle's tangent plane can repeatedly peel off slivers.
        half_volume = part.volume() * 0.5
        best = None
        deepest = samples[depths.argmax()]
        cuts = []
        for axis in np.argsort(-surface.extents):
            low, high = surface.bounds[:, axis]
            cuts.append((axis, (low + high) / 2))
            # Splitting at a planar cavity wall yields full-dimensional wall and floor
            # pieces. Repeated midpoint cuts near that wall can leave coplanar slivers.
            planar = np.abs(surface.face_normals[:, axis]) > 1 - 1e-10
            offsets = np.unique(surface.triangles_center[planar, axis])
            interior = offsets[(low + contact < offsets) & (offsets < high - contact)]
            if len(interior) <= 8:
                cuts.extend((axis, value) for value in interior)
            if low + 0.08 * (high - low) < deepest[axis] < high - 0.08 * (high - low):
                cuts.append((axis, deepest[axis]))
        for axis, distance in cuts:
            normal = np.eye(3)[axis]
            halves = part.split_by_plane(normal, float(distance))
            if any(h.is_empty() or h.volume() <= 0 for h in halves):
                continue
            cost = sum(h.hull().volume() for h in halves)
            cost += 0.005 * abs(halves[0].volume() - half_volume)
            if best is None or cost < best[0]:
                best = cost, halves
        if best is None:
            raise ValueError("Cannot partition concave collider within tolerance")
        pending.extend(best[1])


def optimize(
    mesh, scale, clearance=None, *, convex=False, cache=None, contact_regions=()
):
    ordinary, contact = budget(mesh, scale, clearance)
    vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    key = hashlib.sha256(
        vertices.tobytes()
        + faces.tobytes()
        + repr(
            (
                ordinary,
                contact,
                scale,
                convex,
                contact_regions,
                trimesh.__version__,
                version("manifold3d"),
                version("scipy"),
            )
        ).encode()
        + Path(__file__).read_bytes()
    ).hexdigest()
    cached = Path(cache) / (key + ".npz") if cache else None
    if cached and cached.exists():
        try:
            with np.load(cached, allow_pickle=False) as data:
                report = json.loads(str(data["report"]))
                meshes = [
                    trimesh.Trimesh(data[f"v{i}"], data[f"f{i}"], process=False)
                    for i in range(report["count"])
                ]
            return meshes, dict(report, cache_hit=True)
        except (BadZipFile, EOFError, OSError, KeyError, ValueError):
            # A fresh atomic cache write replaces an incomplete/corrupt entry.
            pass

    clean = trimesh.Trimesh(vertices, faces, process=True)
    if not len(clean.faces):
        raise ValueError("Empty collision component")
    stats = {"decomposition": "authored" if convex else "solid_clipping"}
    strict = bool(clearance or contact_regions)
    if convex:
        if not clean.is_volume or not clean.is_convex:
            raise ValueError("Declared convex component is not a closed convex volume")
        references = [clean]
    elif clean.is_volume or solid(clean).volume() > 0:
        references = closed_proxies(clean, contact, stats, scale, strict)
    else:
        references = closed_proxies(
            thicken_sheet(clean, contact), contact, stats, scale, strict
        )
    result, errors, contact_errors = [], [], []
    reference_faces = 0
    for reference in references:
        reference_faces += len(reference.faces)
        local_budget = contact * (0.5 if not convex else 1.0)
        candidate, error, contact_error = simplify_hull(
            reference,
            local_budget,
            local_budget if clearance else ordinary * (0.5 if not convex else 1.0),
            contact_regions,
        )
        result.append(candidate)
        errors.append(error * scale)
        contact_errors.append(contact_error * scale)
    if not result:
        raise ValueError("Collision compilation produced no components")
    report = dict(
        count=len(result),
        input_faces=len(faces),
        faces=sum(len(m.faces) for m in result),
        ordinary_budget_m=ordinary * scale,
        contact_budget_m=contact * scale,
        max_hull_inward_bound_m=max(errors),
        max_contact_vertex_inward_bound_m=max(contact_errors),
        hull_outward_bound_m=0.0,
        cache_hit=False,
        cache_key=key,
        reference_faces=reference_faces,
        **stats,
    )
    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"report": np.array(json.dumps(report))}
        for i, m in enumerate(result):
            arrays.update({f"v{i}": m.vertices, f"f{i}": m.faces})
        with NamedTemporaryFile(dir=cached.parent, suffix=".npz", delete=False) as tmp:
            try:
                np.savez(tmp, **arrays)
                tmp.flush()
                os.replace(tmp.name, cached)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    return result, report


def thicken_sheet(mesh, tolerance):
    """Close an oriented two-sided surface with a shell inside its error budget."""
    mesh = mesh.copy()
    mesh.fix_normals()
    offset = mesh.vertex_normals * (tolerance * 0.125)
    count = len(mesh.vertices)
    edges, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    if (counts > 2).any():
        raise ValueError("Non-manifold contact sheet requires a solid proxy")
    boundary = set(map(tuple, edges[counts == 1]))
    rim = [(a, b) for a, b in mesh.edges if tuple(sorted((a, b))) in boundary]
    faces = list(mesh.faces) + list(mesh.faces[:, ::-1] + count)
    for a, b in rim:
        faces.extend(((b, a, a + count), (b, a + count, b + count)))
    shell = trimesh.Trimesh(
        np.vstack((mesh.vertices + offset, mesh.vertices - offset)), faces, process=True
    )
    if not shell.is_volume:
        raise ValueError("Cannot form a closed contact shell; supply convex_components")
    return shell
