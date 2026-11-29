"""Recover parallel perforated plates from observed rims and calibrated silhouettes."""

import cv2
import numpy as np
import trimesh
from calibrated_targets import on_plane, project
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from tracking_spec import write_json


def rims(row):
    mask = cv2.imread(row["mask"], 0)
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 28:
        return None
    image = cv2.imread(row["rgb"])[y : y + h, x : x + w]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Find the illuminated connected sheet and the closed rims inside it.
    candidates = []
    for q in (0.50, 0.55, 0.60, 0.65, 0.70):
        bright = (
            (gray >= np.quantile(gray[mask[y : y + h, x : x + w] > 0], q))
            & (mask[y : y + h, x : x + w] > 0)
        ).astype("uint8")
        contours, hierarchy = cv2.findContours(
            bright, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
        )
        if hierarchy is None:
            continue
        for i, outline in enumerate(contours):
            if cv2.contourArea(outline) < 0.45 * w * h:
                continue
            holes = []
            for j in np.flatnonzero(hierarchy[0, :, 3] == i):
                c = contours[j]
                if len(c) < 10:
                    continue
                (u, v), (a, b), angle = cv2.fitEllipse(c)
                if a < 0.10 * min(w, h) or b > 0.48 * min(w, h) or a / b < 0.6:
                    continue
                if not 0.84 < cv2.contourArea(c) / (np.pi * a * b / 4) < 1.12:
                    continue
                holes.append([u + x, v + y, a / 2, b / 2, np.deg2rad(angle)])
            if len(holes) >= 4:
                rect = cv2.minAreaRect(outline)
                if cv2.contourArea(outline) < 0.86 * np.prod(rect[1]):
                    continue
                candidates.append(
                    (len(holes), np.array(holes), cv2.boxPoints(rect) + [x, y])
                )
    if not candidates:
        return None
    _, holes, quad = max(candidates, key=lambda c: c[0])
    return holes, quad


def measure_stack(row, quad, rows, world, cloud):
    normal = world[:3, 2]
    level = world[:3, 3] @ normal
    contours = []
    for r in rows:
        m = cv2.imread(r["mask"], 0)
        c = max(
            cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
            key=cv2.contourArea,
        )[:, 0]
        contours.append(cv2.convexHull(c).reshape(-1, 2))
    directions = np.stack(
        [np.cos(np.arange(32) * np.pi / 16), np.sin(np.arange(32) * np.pi / 16)]
    )
    supports = [(c @ directions).max(0) for c in contours]

    def corners(top, base):
        upper = on_plane(row, quad, normal, level + top)
        return np.vstack([upper, upper + (base - top) * normal])

    def error(t):
        top, base = t
        if top <= base:
            return 1e5 + abs(top - base) * 1e4
        pts = corners(top, base)
        losses = []
        for r, s in zip(rows, supports):
            uv, _ = project(r, pts)
            losses.extend(np.abs((uv @ directions).max(0) - s))
        return np.mean(np.minimum(losses, 15))

    lo, hi = np.percentile(cloud[:, 2], [0.1, 99.9])
    vals = np.linspace(lo, hi, 30)
    start = min(((a, b) for a in vals for b in vals if a > b), key=error)
    sol = minimize(error, start, method="Nelder-Mead", options={"xatol": 0.0001})
    top, base = sol.x
    if top - base <= 0.004 or sol.fun > 9:
        raise ValueError("Layer height not resolved in calibrated silhouettes")
    pts = (corners(top, base) - world[:3, 3]) @ world[:3, :3]
    return top, base, pts[:4, :2], float(sol.fun)


def solid_plate(outline, holes, z, thickness):
    import manifold3d as mf

    section = mf.CrossSection([outline], mf.FillRule.EvenOdd)
    for x, y, r in holes:
        section = section - mf.CrossSection.circle(r, 32).translate([x, y])
    model = section.extrude(thickness).translate([0.0, 0.0, z])
    obj = model.to_mesh()
    return trimesh.Trimesh(obj.vert_properties[:, :3], obj.tri_verts, process=True)


def plate_colliders(outline, holes, z, thickness):
    """Triangulate the perforated section, then merge adjacent cells that stay convex."""
    import manifold3d as mf

    section = mf.CrossSection([outline], mf.FillRule.EvenOdd)
    for x, y, r in holes:
        section = section - mf.CrossSection.circle(r, 16).translate([x, y])
    polygons = section.to_polygons()
    vertices = np.concatenate(polygons)
    triangles = mf.triangulate(polygons)
    cells = {i: tuple(t) for i, t in enumerate(triangles)}
    changed = True
    while changed:
        changed = False
        sides = {}
        for i, ids in list(cells.items()):
            for a, b in zip(ids, ids[1:] + ids[:1]):
                other = sides.get((b, a))
                if other is None or other not in cells:
                    sides[(a, b)] = i
                    continue
                combined = np.array(sorted(set(ids) | set(cells[other])))
                points = vertices[combined]
                hull = ConvexHull(points)

                def area(indices):
                    xy = vertices[list(indices)]
                    return (
                        abs(
                            np.dot(xy[:, 0], np.roll(xy[:, 1], 1))
                            - np.dot(xy[:, 1], np.roll(xy[:, 0], 1))
                        )
                        / 2
                    )

                if hull.volume - area(ids) - area(cells[other]) < 1e-12:
                    cells[i] = tuple(combined[hull.vertices])
                    del cells[other]
                    changed = True
                    break
    for ids in cells.values():
        xy = vertices[list(ids)]
        points = np.vstack(
            [np.c_[xy, np.full(len(xy), height)] for height in (z, z + thickness)]
        )
        yield trimesh.convex.convex_hull(points)


def opening_clear(mesh, holes, top, thickness):
    # Sample a disk just inside each rim. Intersections further down belong to other layers.
    angles = np.arange(8) * np.pi / 4
    probes = np.vstack(
        [
            np.c_[
                x + 0.72 * r * np.cos(angles),
                y + 0.72 * r * np.sin(angles),
                np.full(8, top + 0.003),
            ]
            for x, y, r in holes
        ]
    )
    pts, idx, _ = mesh.ray.intersects_location(
        probes, np.tile([0, 0, -1], (len(probes), 1)), multiple_hits=True
    )
    hit = np.zeros(len(probes), bool)
    if len(idx):
        hit[
            idx[(pts[:, 2] >= top - thickness - 0.001) & (pts[:, 2] <= top + 0.003)]
        ] = True
    return (~hit).reshape(-1, 8).mean(axis=1)


def preserve_openings(mesh, views, cfg, cloud, world, folder, *, preserve_source=False):
    rows = cfg["views"]
    detections = [(i, rims(row)) for i, row in enumerate(rows)]
    found = [(len(obj[0]), i, obj) for i, obj in detections if obj is not None]
    if not found:
        return mesh, {}
    _, i, (circles, quad) = max(found, key=lambda v: v[0])
    row = rows[i]
    normal = world[:3, 2]
    if len(rows) > 1:
        top, base, outline, err = measure_stack(row, quad, rows, world, cloud)
    else:
        # Metric RGB-D uses the surrounding support plane as z=0. Require
        # independent returns on two levels before constructing two sheets.
        heights = cloud[:, 2]
        bins = np.arange(np.min(heights) - 0.001, np.max(heights) + 0.002, 0.0015)
        counts, edges = np.histogram(heights, bins=bins)
        from scipy.signal import find_peaks

        peaks = (
            find_peaks(
                np.r_[0, counts, 0], distance=4, prominence=max(10, len(cloud) * 0.009)
            )[0]
            - 1
        )
        if len(peaks) < 2:
            raise ValueError(
                "Perforated surface detected; RGB-D does not resolve its layer heights"
            )
        top = edges[peaks[-1]] + 0.00075
        base = 0.0
        outline = (
            on_plane(row, quad, normal, world[:3, 3] @ normal + top) - world[:3, 3]
        ) @ world[:3, :3]
        outline = outline[:, :2]
        err = None
    level = world[:3, 3] @ normal + top
    xy = (on_plane(row, circles[:, :2], normal, level) - world[:3, 3]) @ world[:3, :3]
    radii = []
    for (u, v, a, b, angle), center in zip(circles, xy):
        t = np.arange(36) * 2 * np.pi / 36
        rotation = np.array(
            [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        )
        rim = np.c_[a * np.cos(t), b * np.sin(t)] @ rotation + [u, v]
        local = (on_plane(row, rim, normal, level) - world[:3, 3]) @ world[:3, :3]
        radii.append(np.median(np.linalg.norm(local - center, axis=1)))
    holes = np.c_[xy[:, :2], radii]
    thickness = min((top - base) * 0.12, np.median(holes[:, 2]) * 0.47)
    initial = opening_clear(mesh, holes, top, thickness)
    sheet = {
        "holes": holes.tolist(),
        "outline": outline.tolist(),
        "top_z": top,
        "base_z": base,
        "thickness_m": thickness,
        "rim_camera": row["camera"],
        "silhouette_error_px": err,
        "original_open_ray_fraction": initial.tolist(),
    }
    # The lower sheet needs its own image evidence; below the top plate, only its
    # exposed surfaces can contribute rims. Infer nothing beneath opaque areas.
    bottom = observe_lower(
        rows, holes, outline, world, base + thickness, top, thickness
    )
    sheet["lower_holes"] = bottom.tolist()
    dest = folder / "perforations.json"
    write_json(dest, sheet)
    if preserve_source:
        if min(initial) > 0.94:
            return mesh, {"perforations": "retained", "observed_openings": len(holes)}
        # Cut only the measured openings in their respective surface layers.
        # Hidden supports and the intervening volume stay as reconstructed.
        import manifold3d as mf
        from adaptive_collision import solid, as_mesh
        from fidelity_review import NeedsReview
        welded = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
        original = solid(welded)
        if original.is_empty():
            raise NeedsReview("Cannot cut measured openings into the SAM3D surface")
        result = original
        for rims_at_level, start in ((holes, top - thickness), (bottom, base)):
            for x, y, radius in rims_at_level:
                cutter = mf.Manifold.cylinder(thickness + 0.0004, radius, radius, 48)
                result = result - cutter.translate([x, y, start - 0.0002])
        if result.is_empty():
            raise NeedsReview("Measured openings would remove the source surface")
        repaired = as_mesh(result)
        if min(opening_clear(repaired, holes, top, thickness)) <= 0.94:
            raise NeedsReview("SAM3D geometry still obstructs the observed openings")
        return repaired, {"perforations": "local_rim_cuts", "observed_openings": len(holes)}
    if (
        min(initial) > 0.94
        and abs(mesh.bounds[0, 2] - base) < 0.003
        and abs(mesh.bounds[1, 2] - top) < 0.003
    ):
        from rigid_usd import collision_hulls

        proxies = trimesh.util.concatenate(
            [
                trimesh.Trimesh(v, f, process=False)
                for v, f in collision_hulls(mesh.vertices, mesh.faces)
            ]
        )
        clear = opening_clear(proxies, holes, top, thickness)
        sheet["original_collision_open_ray_fraction"] = clear.tolist()
        write_json(dest, sheet)
        if min(clear) > 0.94:
            return mesh, {"perforations": "retained", "observed_openings": len(holes)}
    lower = solid_plate(outline, bottom, base, thickness)
    upper = solid_plate(outline, holes, top - thickness, thickness)
    # Keep supports inside the measured outer walls and clear of all measured openings.
    supports = []
    for corner in outline:
        interior = outline.mean(0) - corner
        probes = (
            corner
            + np.array(
                np.meshgrid(np.linspace(0.035, 0.32, 15), np.linspace(0.055, 0.38, 15))
            )
            .reshape(2, -1)
            .T
            * interior
        )
        all_rims = np.vstack([holes, bottom])
        room = (
            np.linalg.norm(probes[:, None] - all_rims[None, :, :2], axis=2)
            - all_rims[:, 2]
        ).min(1)
        room = np.minimum(
            room,
            [cv2.pointPolygonTest(outline.astype("f"), tuple(v), True) for v in probes],
        )
        center = probes[room.argmax()]
        radius = min(room.max() * 0.8, thickness)
        if radius <= 0.0007:
            continue
        part = trimesh.creation.cylinder(
            radius=radius, height=top - base - 2 * thickness, sections=16
        )
        part.apply_translation([*center, (base + top) / 2])
        supports.append(part)
    if len(supports) < 2:
        raise ValueError("Insufficient space for supporting members between plate rims")
    result = trimesh.util.concatenate([upper, lower, *supports])
    directory = folder / "functional-collision"
    directory.mkdir(exist_ok=True)
    y_up = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    cells = [
        *plate_colliders(outline, holes, top - thickness, thickness),
        *plate_colliders(outline, bottom, base, thickness),
        *supports,
    ]
    for idx, cell in enumerate(cells):
        cell.copy().apply_transform(y_up).export(
            directory / f"cell-{idx:04d}.obj", digits=12
        )
    sheet["collision_components"] = len(cells)

    # Give the photo baker a surface-color prior from the top sheet for occluded triangles.
    im = cv2.cvtColor(cv2.imread(row["rgb"]), cv2.COLOR_BGR2RGB)
    coords = np.rint(
        0.5 * (circles[:, :2] + np.roll(circles[:, :2], 1, axis=0))
    ).astype(int)
    color = np.median(im[coords[:, 1], coords[:, 0]], axis=0).astype("u1")
    from hybrid_surface import srgb_to_linear

    result.visual.face_colors = np.r_[
        np.rint(srgb_to_linear(color / 255.0) * 255).astype("uint8"), 255
    ]
    sheet.update(
        repaired=True,
        supports="corner posts inferred within observed side envelope",
        opening_ray_fraction=opening_clear(result, holes, top, thickness).tolist(),
    )
    if min(sheet["opening_ray_fraction"]) < 0.99:
        raise ValueError("Repaired plate still blocks a measured opening")
    write_json(dest, sheet)
    return result, {
        "perforations": "repaired",
        "observed_openings": len(holes),
        "lower_openings": len(bottom),
    }


def observe_lower(rows, holes, outline, world, surface, top, thickness):
    """Fit visible circular dark rims on the lower plane in rectified oblique photos."""
    found = []
    for row in rows:
        pixels_per_m = 1400
        lo = outline.min(0)
        hi = outline.max(0)
        h, w = np.ceil((hi - lo)[::-1] * pixels_per_m).astype(int)
        if h < 8 or w < 8:
            continue
        yy, xx = np.indices((h, w))
        local = np.c_[
            xx.ravel() / pixels_per_m + lo[0],
            yy.ravel() / pixels_per_m + lo[1],
            np.full(w * h, surface),
        ]
        pts = local @ world[:3, :3].T + world[:3, 3]
        uv, _ = project(row, pts)
        im = cv2.imread(row["rgb"], 0)
        gray = cv2.remap(
            im,
            uv[:, 0].reshape(h, w).astype("f"),
            uv[:, 1].reshape(h, w).astype("f"),
            cv2.INTER_LINEAR,
        )
        # Reject circles that coincide with a top rim projected into this lower plane.
        camera = np.linalg.inv(np.asarray(row["world_to_camera"]))[:3, 3]
        camera = (camera - world[:3, 3]) @ world[:3, :3]
        top_xy = local[:, :2] + (camera[:2] - local[:, :2]) * (
            (top - surface) / (camera[2] - surface)
        )
        visible = np.ones(w * h, bool)
        interior = np.array(
            [
                cv2.pointPolygonTest(outline.astype("f"), tuple(p), False) >= 0
                for p in top_xy
            ]
        )
        visible[interior] = False
        for x, y, r in holes:
            visible |= np.linalg.norm(top_xy - [x, y], axis=1) < r * 0.88
        visible = visible.reshape(h, w)
        for threshold in np.percentile(gray, [20, 32, 44]):
            cs = cv2.findContours(
                (gray < threshold).astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
            )[0]
            for c in cs:
                if len(c) < 10:
                    continue
                (u, v), (a, b), _angle = cv2.fitEllipse(c)
                radius = (a + b) / 4 / pixels_per_m
                if (
                    not 0.28 * min(holes[:, 2]) < radius < 1.05 * max(holes[:, 2])
                    or a / b < 0.68
                ):
                    continue
                cx, cy = round(u), round(v)
                if not (0 <= cx < w and 0 <= cy < h and visible[cy, cx]):
                    continue
                if not 0.82 < cv2.contourArea(c) / (np.pi * a * b / 4) < 1.12:
                    continue
                center = np.array([u, v]) / pixels_per_m + lo
                if (
                    cv2.pointPolygonTest(outline.astype("f"), tuple(center), True)
                    < radius
                ):
                    continue
                if all(
                    np.linalg.norm(center - p[:2]) > max(radius, p[2]) for p in found
                ):
                    found.append(np.r_[center, radius])
    # Only accept a lower aperture whose projected center supports the registered
    # pattern; otherwise a visible upper rim may masquerade as a second opening.
    lower = []
    for x, y, r in holes:
        neighbors = [
            p
            for p in found
            if np.linalg.norm(p[:2] - [x, y]) < 0.65 * r and p[2] < 0.88 * r
        ]
        if neighbors:
            best = min(neighbors, key=lambda p: np.linalg.norm(p[:2] - [x, y]))
            lower.append(best)
    return np.asarray(lower).reshape(-1, 3)
