"""Metric silhouette intersection and registration in a common calibrated camera frame."""

import itertools
import json

import cv2
import numpy as np
import trimesh
from bake_asset_photos import bake_geometry
from calibrated_targets import project, triangulate
from hybrid_surface import srgb_to_linear, write_obj
from photo_bake import View
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from tracking_spec import write_json


def prepare_hull(target, folder):
    rows = target["views"]
    masks = [cv2.imread(r["mask"], 0) for r in rows]
    bounds = [cv2.boundingRect(m) for m in masks]
    center = triangulate(rows, [[x + w / 2, y + h / 2] for x, y, w, h in bounds])
    extent = max(
        max(w, h) * project(row, center[None])[1][0] / row["intrinsics"][0][0]
        for row, (x, y, w, h) in zip(rows, bounds)
    )
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("Invalid triangulated object distance")
    step = extent / 85
    axis = np.arange(-0.7 * extent, 0.7 * extent, step)
    grid = (
        np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        + center
    )
    inside = np.ones(len(grid), bool)
    for row, mask in zip(rows, masks):
        uv, z = project(row, grid)
        x, y = np.round(uv).astype(int).T
        ok = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0]) & (z > 0)
        full = cv2.dilate(mask, np.ones((3, 3), "uint8"))
        ok[ok] = full[y[ok], x[ok]] > 0
        inside &= ok
    cloud = grid[inside]
    if len(cloud) < 80:
        raise ValueError("Insufficient common calibrated silhouette volume")
    up = np.array(target["up"])
    horiz = cloud - (cloud @ up)[:, None] * up
    x = np.linalg.svd(horiz - horiz.mean(0), full_matrices=False)[2][0]
    basis = np.column_stack([x, np.cross(up, x), up])
    local = cloud @ basis
    origin = np.r_[
        np.mean(np.percentile(local[:, :2], [0.5, 99.5], axis=0), axis=0),
        np.percentile(local[:, 2], 0.5),
    ]
    world = np.eye(4)
    world[:3, :3] = basis
    world[:3, 3] = basis @ origin
    np.savez_compressed(
        folder / "hull.npz",
        points=(local - origin).astype("f"),
        world=world,
        pitch=step,
    )
    for row, mask in zip(rows, masks):
        uv, z = project(row, cloud)
        x, y = np.rint(uv).astype(int).T
        depth = np.full(mask.shape, np.inf, "f")
        np.minimum.at(depth, (y, x), z)
        box = cv2.boundingRect(mask)
        xx, yy, ww, hh = box
        near = depth[yy : yy + hh, xx : xx + ww]
        if not np.isfinite(near).any():
            raise ValueError("No hull depth in object crop")
        nearest = distance_transform_edt(
            ~np.isfinite(near), return_distances=False, return_indices=True
        )
        background = float(np.max(z)) + step
        image = np.full(mask.shape, background, "f")
        image[yy : yy + hh, xx : xx + ww] = np.where(
            mask[yy : yy + hh, xx : xx + ww], near[tuple(nearest)], background
        )
        path = folder / (row["id"] + "-silhouette-depth.npy")
        np.save(path, image)
        row["depth"] = str(path)
        row["depth_provenance"] = "visual hull, derived from calibrated silhouettes"


def register(source, cloud):
    """Use all proper PCA-axis permutations; compare surfaces in metric coordinates."""
    center = source.vertices.mean(0)
    axes = np.linalg.svd(source.vertices - center, full_matrices=False)[2]
    pts = (source.vertices - center) @ axes.T
    lo, hi = np.percentile(cloud, [0.1, 99.9], axis=0)
    tree = cKDTree(cloud)
    best = None
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            rot = axes[list(perm)].T * signs
            if np.linalg.det(rot) < 0:
                continue
            v = pts[:, perm] * signs
            a, b = np.percentile(v, [0.1, 99.9], axis=0)
            v = (v - a) * (hi - lo) / (b - a) + lo
            sample = v[:: max(1, len(v) // 1100)]
            score = (
                tree.query(sample)[0].mean()
                + cKDTree(sample).query(cloud[:: max(1, len(cloud) // 1200)])[0].mean()
            )
            if best is None or score < best[0]:
                best = score, v
    mesh = source.copy()
    mesh.vertices = best[1]
    return mesh


def fit_projected_extents(source, initial, world, rows):
    """Remove visual hull inflation by fitting the SAM surface to all observed outlines."""
    from scipy.optimize import least_squares
    from scipy.spatial import ConvexHull

    angle = np.arange(48) * (2 * np.pi / 48)
    directions = np.stack((np.cos(angle), np.sin(angle)))
    observed = []
    for row in rows:
        contour = cv2.convexHull(cv2.findNonZero(cv2.imread(row["mask"], 0))).reshape(-1, 2)
        observed.append(np.max(contour @ directions, axis=0))

    # Evaluate the upright SAM orientation as well as the hull-derived PCA axes.
    upright = source.vertices[:, [0, 2, 1]].copy()
    upright[:, 1] *= -1
    center = initial.bounds.mean(0)
    best = None
    for vertices in (upright, initial.vertices):
        xyz = vertices - (vertices.max(0) + vertices.min(0)) / 2
        size = np.ptp(xyz, axis=0)
        xyz *= max(initial.extents) / max(size)
        surface = xyz[ConvexHull(xyz).vertices]
        def transform(points, params):
            scaled = points * np.exp(params[:3])
            height = points[:, 2] / np.ptp(xyz[:, 2])
            scaled[:, :2] *= (1 + height * params[6])[:, None]
            return scaled + params[3:6] + center

        def residual(params):
            pts = transform(surface, params) @ world[:3, :3].T + world[:3, 3]
            errors = [np.max(project(row, pts)[0] @ directions, axis=0) - outline
                      for row, outline in zip(rows, observed)]
            return np.r_[np.concatenate(errors), 4 * (params[:3] - params[:3].mean()), 4 * params[6]]
        fit = least_squares(residual, np.zeros(7), loss="soft_l1", f_scale=1,
                            bounds=(np.r_[[-2.5]*3, [-max(initial.extents)]*3, -0.35],
                                    np.r_[[2.5]*3, [max(initial.extents)]*3, 0.35]))
        cost = float(np.mean(abs(fit.fun)))
        if best is None or cost < best[0]:
            best = (cost, transform(xyz, fit.x))
    mesh = source.copy()
    mesh.vertices = best[1]
    return mesh


def write_asset(folder, mesh, views, report, *, fallback=None):
    for v in views:
        v.prepare({"body": mesh})
    textured, appearance = bake_geometry("body", mesh, views, 1024, fallback=fallback)
    dest = folder / "metric"
    dest.mkdir(exist_ok=True)
    textured.apply_transform(
        trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    )
    textured.export(dest / "visual.glb")
    textured.visual.material.baseColorTexture.save(dest / "visual.png")
    write_obj(
        dest / "visual.obj",
        textured.vertices,
        textured.faces,
        textured.vertex_normals,
        textured.visual.uv,
        textured.faces,
    )
    write_json(dest / "fit.json", dict(**report, appearance=appearance))


def run(config, reviewed=None, *, preserve_source=False):
    cfg = json.loads(config.read_text())
    folder = config.parent
    data = np.load(folder / "hull.npz")
    world = data["world"]
    cloud = data["points"]
    operator = "calibrated_silhouettes"
    detail = {}
    components = []
    slender = None
    lattice = reviewed and reviewed["operator"] == "lattice_wall"
    if reviewed and not lattice:
        from reviewed_metric_geometry import assemble_plates, fit_revolved

        operator = reviewed["operator"]
        if operator == "revolved_profile":
            mesh, world, components, detail = fit_revolved(cfg["views"], reviewed, world[:3, 2])
        elif operator == "plate_assembly":
            mesh, world, components, detail = assemble_plates(reviewed)
        else:
            raise ValueError(f"Unknown reviewed metric geometry operator: {operator}")
    else:
        source = trimesh.load(
            folder / "sam3d/consensus-seed42/mesh.glb", force="mesh", process=False
        )
        slender = fit_slender(source, cfg["views"], world, cloud, preserve_source=preserve_source)
        if slender:
            mesh = slender[0]
        else:
            mesh = register(source, cloud)
            if preserve_source or lattice:
                mesh = fit_projected_extents(source, mesh, world, cfg["views"])
    if lattice:
        from reviewed_metric_geometry import lattice_wall
        mesh, components = lattice_wall(mesh, reviewed)
        operator = "lattice_wall"
        detail = reviewed
    precise_axial = slender is not None and len(slender) == 3
    views = []
    appearance_rows = cfg["views"] + (cfg.get("verification_views", []) if reviewed else [])
    for r in appearance_rows:
        if precise_axial and r.get("mask_color_agreement", 1.0) < 0.5:
            continue
        im = cv2.cvtColor(cv2.imread(r["rgb"]), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(r["mask"], 0)
        views.append(
            View(
                r["camera"],
                r["frame"],
                im,
                np.array(r["intrinsics"]),
                np.asarray(r["world_to_camera"]) @ world,
                valid={"*": mask},
            )
        )
    if reviewed:
        details = {"reviewed_geometry": detail}
        # Unseen texture charts inherit a color from these observations.
        measured = []
        for view, row in zip(views, appearance_rows, strict=True):
            mask = cv2.imread(row["mask"], 0)
            interior = cv2.erode(mask, np.ones((7, 7), "uint8")) > 0
            if interior.any():
                measured.append(np.median(view.image[interior], axis=0))
        if measured:
            color = srgb_to_linear(np.median(measured, axis=0) / 255)
            material = trimesh.visual.material.PBRMaterial(
                baseColorFactor=np.r_[color, 1.0],
                roughnessFactor=0.72,
                metallicFactor=0,
            )
            mesh.visual = trimesh.visual.TextureVisuals(material=material)
    else:
        from perforated_geometry import preserve_openings

        mesh, details = preserve_openings(mesh, views, cfg, cloud, world, folder, preserve_source=preserve_source)
    checks = []
    for row in cfg.get("verification_views", []):
        reference = cv2.imread(row["mask"], 0)
        uv, z = project(row, mesh.vertices @ world[:3, :3].T + world[:3, 3])
        check = np.zeros_like(reference)
        if np.any(z <= 0):
            continue
        cv2.fillConvexPoly(check, cv2.convexHull(np.rint(uv).astype("int32")), 1)
        contour = cv2.findNonZero(reference)
        if contour is None:
            continue
        observed = np.zeros_like(reference)
        cv2.fillConvexPoly(observed, cv2.convexHull(contour), 1)
        checks.append(
            {
                "camera": row["camera"],
                "frame": row["frame"],
                "outer_silhouette_iou": float(
                    np.sum(check & observed) / max(1, np.sum(check | observed))
                ),
                "mask_color_agreement": row.get("mask_color_agreement"),
            }
        )
    details["held_out_views"] = checks
    if slender:
        details["slender_fit"] = slender[1]
    if precise_axial:
        components = [cell.convex_hull for cell in slender[2]]
    if components:
        directory = folder / "functional-collision"
        directory.mkdir(exist_ok=True)
        y_up = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
        for index, component in enumerate(components):
            component.copy().apply_transform(y_up).export(
                directory / f"cell-{index:04d}.obj", digits=12
            )
    write_asset(
        folder,
        mesh,
        views,
        {
            "operator": operator,
            "world_from_asset": world.tolist(),
            "dimensions_m": mesh.extents.tolist(),
            **details,
        },
    )


def fit_slender(source, rows, world, cloud, *, preserve_source=False):
    """Fit the axis and aspect ratio to clear silhouettes of an elongated resting object."""
    from scipy.optimize import least_squares

    evidence = []
    for row in rows:
        m = cv2.imread(row["mask"], 0)
        yy, xx = np.where(m > 0)
        points = np.column_stack([xx, yy])
        center = points.mean(0)
        along = np.linalg.svd(points - center, full_matrices=False)[2][0]
        normal = np.array([-along[1], along[0]])
        v = (points - center) @ along
        intervals = np.percentile(v, [0.4, 99.6])
        mid = center + intervals.mean() * along
        span = np.ptp(intervals)
        lateral = (points - center) @ normal
        width = np.ptp(np.percentile(lateral, [1, 99]))
        if span > 2.9 * width:
            evidence.append((row, mid, along, span, width))
    if len(evidence) < 2:
        return None
    basis = world[:3, :3]
    origin = world[:3, 3]

    def endpoints(theta):
        angle = theta[3]
        axis = np.array([np.cos(angle), np.sin(angle), 0])
        return theta[:3] + theta[4] * np.array([-axis, axis]) / 2

    def residual(theta):
        ends = endpoints(theta) @ basis.T + origin
        errors = []
        for row, mid, direction, span, width in evidence:
            uv, z = project(row, ends)
            delta = uv[1] - uv[0]
            if delta @ direction < 0:
                delta = -delta
            errors.extend(uv.mean(0) - mid)
            errors.extend(delta - span * direction)
            errors.append(
                np.mean(np.diag(row["intrinsics"])[:2]) * theta[5] / z.mean() - width
            )
        return errors

    result = []
    for ang in [0, np.pi / 2]:
        theta = np.r_[
            np.median(cloud, axis=0),
            ang,
            max(np.ptp(cloud, axis=0)),
            np.min(np.ptp(cloud, axis=0)),
        ]
        result.append(least_squares(residual, theta, loss="soft_l1", f_scale=2))
    best = min(result, key=lambda s: s.cost)
    theta = best.x
    if (
        min(theta[4:]) <= 0
        or theta[4] / theta[5] < 2.7
        or np.median(np.abs(residual(theta))) > 5
    ):
        return None
    native = source.vertices - source.vertices.mean(0)
    axes = np.linalg.svd(native, full_matrices=False)[2].T
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    points = native @ axes
    low, high = points.min(0), points.max(0)
    c, s = np.cos(theta[3]), np.sin(theta[3])
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    # Estimate the radius of each longitudinal station using the clearest mask.
    # A wide cap must not set the diameter of the part that enters an aperture.
    row, mid, direction, span, width = evidence[0]
    ends = endpoints(theta) @ basis.T + origin
    uv, z = project(row, ends)
    direction = (uv[1] - uv[0]) / np.linalg.norm(uv[1] - uv[0])
    perpendicular = np.array([-direction[1], direction[0]])
    yy, xx = np.where(cv2.imread(row["mask"], 0) > 0)
    pixels = np.c_[xx, yy] - mid
    longitudinal = pixels @ direction / span + 0.5
    transverse = pixels @ perpendicular
    stations = np.linspace(0, 1, 21)
    radii = []
    for station in stations:
        band = abs(longitudinal - station) < 0.029
        if band.sum() < 3:
            radii.append(np.nan)
        else:
            # Pixel center spans are lower bounds on the silhouette width.
            pixels_w = np.ptp(np.percentile(transverse[band], [2, 98])) + 0.6
            radii.append(
                0.5 * pixels_w * np.interp(station, [0, 1], z) / row["intrinsics"][0][0]
            )
    good = np.isfinite(radii)
    profile = np.interp(stations, stations[good], np.asarray(radii)[good])
    # An oblique view sees the near edge of a cap beyond its axial endpoint.
    # Reproject the finite-radius envelope when measuring length and the center.
    cap_sign = 1 if profile[-3] > profile[2] else -1
    if not preserve_source:
        profile[0 if cap_sign == 1 else -1] = 0
    phases = np.arange(32) * 2 * np.pi / 32

    def silhouette_residual(parameters):
        center3 = parameters[:3]
        length = parameters[3]
        local = np.stack(
            np.broadcast_arrays(
                (stations[:, None] - 0.5) * length,
                profile[:, None] * np.cos(phases),
                profile[:, None] * np.sin(phases),
            ),
            axis=-1,
        )
        xyz = (local.reshape(-1, 3) @ rot.T + center3) @ basis.T + origin
        errors = []
        for row, mid, direction, span, width in evidence:
            plane, _ = project(row, xyz)
            along = (plane - mid) @ direction
            side = (plane - mid) @ np.array([-direction[1], direction[0]])
            errors.extend(
                [
                    along.min() + span / 2,
                    along.max() - span / 2,
                    (side.max() + side.min()) / 2,
                ]
            )
        return errors

    calibrated = least_squares(
        silhouette_residual, np.r_[theta[:3], theta[4]], loss="soft_l1", f_scale=1
    )
    if calibrated.x[3] <= 0:
        raise ValueError("Invalid finite-radius silhouette fit")
    theta[:3] = calibrated.x[:3]
    theta[4] = calibrated.x[3]
    from axial_geometry import fit_capped_round_end

    regular = None if preserve_source else fit_capped_round_end(
        rows, world, theta[:3], rot[:, 0] * cap_sign, theta[4]
    )
    if regular is not None:
        return regular
    fraction = (points[:, 0] - low[0]) / (high[0] - low[0])
    radial = points[:, 1:] - (low[1:] + high[1:]) / 2
    # Match cap and tip via the larger end radius before aligning the SAM3D surface.
    length_r = np.linalg.norm(radial, axis=1)
    if (
        np.percentile(length_r[fraction < 0.15], 85)
        - np.percentile(length_r[fraction > 0.85], 85)
    ) * (profile[2] - profile[-3]) < 0:
        fraction = 1 - fraction
        radial[:, 0] *= -1
    envelopes = []
    for station in stations:
        band = abs(fraction - station) < 0.07
        envelopes.append(
            np.percentile(length_r[band], 95) if band.any() else np.median(length_r)
        )
    radius = np.interp(fraction, stations, profile)
    radial *= np.minimum(
        radius / np.maximum(np.interp(fraction, stations, envelopes), 1e-8),
        radius / np.maximum(length_r, 1e-8),
    )[:, None]
    points = np.c_[(fraction - 0.5) * theta[4], radial]
    mesh = source.copy()
    mesh.vertices = points @ rot.T + theta[:3]
    return mesh, {
        "length_m": theta[4],
        "width_m": theta[5],
        "axis": rot[:, 0].tolist(),
        "center": theta[:3].tolist(),
        "cap_sign": cap_sign,
        "radial_profile_m": profile.tolist(),
        "median_residual_px": float(np.median(np.abs(calibrated.fun))),
        "cameras": [r["camera"] for r, *_ in evidence],
    }
