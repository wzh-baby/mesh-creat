"""Fit capped, round-ended solids when calibrated side silhouettes agree."""

from dataclasses import dataclass

import cv2
import numpy as np
import trimesh
from calibrated_targets import project
from hybrid_surface import srgb_to_linear
from scipy.optimize import least_squares


@dataclass
class Silhouette:
    row: dict
    pixels: np.ndarray
    coordinates: np.ndarray
    origin: np.ndarray
    axes: np.ndarray
    locations: np.ndarray
    widths: np.ndarray
    midpoints: np.ndarray
    radii: np.ndarray


def axial_profile(length, tip_radius, neck_radius, cap_radius, cap_length):
    """Meridian ordered from the round tip to the flat cap."""
    angles = np.linspace(0, np.pi / 2, 13)
    shoulder = length - cap_length
    # Keep the photographic material transition near the shoulder. On a single
    # long strip, a jointly averaged shoulder vertex would tint the entire stem.
    fraction = np.r_[np.linspace(0.1, 0.9, 9), 0.995, 1.0]
    stem = np.vstack(
        [
            np.c_[tip_radius * np.sin(angles), tip_radius * (1 - np.cos(angles))],
            np.c_[
                tip_radius + fraction * (neck_radius - tip_radius),
                tip_radius + fraction * (shoulder - tip_radius),
            ],
        ]
    )
    bevel = max(0, min(0.12 * cap_length, 0.42 * (cap_radius - neck_radius)))
    cap = np.array(
        [
            [cap_radius - bevel, shoulder],
            [cap_radius, shoulder + bevel],
            [cap_radius, length - bevel],
            [cap_radius - bevel, length],
            [0, length],
        ]
    )
    return stem, cap


def view_sections(row, center, axis, length, world):
    if row.get("mask_color_agreement", 1.0) < 0.5:
        return None
    contour = cv2.findNonZero(cv2.imread(row["mask"], 0))
    if contour is None:
        return None
    pixels = contour.reshape(-1, 2)
    ends = center + np.array([-0.5, 0.5])[:, None] * length * axis
    projected, depth = project(row, ends @ world[:3, :3].T + world[:3, 3])
    span = np.linalg.norm(projected[1] - projected[0])
    if not np.isfinite(span) or span < 1 or np.any(depth <= 0):
        return None
    along = (projected[1] - projected[0]) / span
    axes = np.column_stack((along, [-along[1], along[0]]))
    origin = projected[0]
    coords = (pixels - origin) @ axes
    stations = np.arange(0.05, 1.0, 0.05)
    widths, lateral = [], []
    for station in stations:
        values = coords[abs(coords[:, 0] / span - station) < 0.026, 1]
        if len(values) < 5:
            return None
        interval = np.percentile(values, [3, 97])
        widths.append(np.ptp(interval) + 0.65)
        lateral.append(interval.mean())
    radii = np.array(widths) * np.interp(stations, [0, 1], depth)
    radii /= 2 * row["intrinsics"][0][0]
    shaft = radii[4:15]
    cap = np.median(radii[-3:])
    if not 1.10 * shaft.max() < cap < 1.9 * shaft.min():
        return None
    if shaft.max() > 1.35 * shaft.min() or radii[0] > 1.02 * shaft.mean():
        return None
    return Silhouette(
        row,
        pixels,
        coords,
        origin,
        axes,
        span * stations,
        np.array(widths),
        np.array(lateral),
        radii,
    )


def sample_rings(profile, length, angle, center):
    phases = np.arange(32) * np.pi / 16
    radius, station = profile.T
    local = np.stack(
        np.broadcast_arrays(
            station[:, None] - length / 2,
            radius[:, None] * np.cos(phases),
            radius[:, None] * np.sin(phases),
        ),
        axis=-1,
    )
    c, s = np.cos(angle), np.sin(angle)
    basis = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return local.reshape(-1, 3) @ basis.T + center, basis


def silhouette_width(outline, locations):
    start = outline
    end = np.roll(outline, -1, axis=0)
    dx = end[:, 0] - start[:, 0]
    relative = locations[:, None] - start[None, :, 0]
    alpha = relative / np.where(abs(dx) > 1e-7, dx, 1e-7)
    inside = (alpha >= 0) & (alpha <= 1)
    sides = start[:, 1] + alpha * (end[:, 1] - start[:, 1])
    low = np.where(inside, sides, np.inf).min(axis=1)
    high = np.where(inside, sides, -np.inf).max(axis=1)
    return low, high


def photo_palette(views, world, center, axis, length, cap_length):
    """Use observed material colors as the fallback under the photo atlas."""
    ends = center + np.array([-0.5, 0.5])[:, None] * length * axis
    ends = ends @ world[:3, :3].T + world[:3, 3]
    colors = []
    for view in views:
        image = cv2.cvtColor(cv2.imread(view.row["rgb"]), cv2.COLOR_BGR2RGB)
        endpoints, _ = project(view.row, ends)
        direction = endpoints[1] - endpoints[0]
        along = (view.pixels - endpoints[0]) @ direction / (direction @ direction)
        central = abs(view.coordinates[:, 1]) < np.median(view.widths) * 0.28
        pair = []
        for low, high in [(0.25, 0.65), (1 - cap_length / (2 * length), 1.0)]:
            use = central & (along > low) & (along < high)
            if use.any():
                xx, yy = view.pixels[use].T
                pair.append(np.median(image[yy, xx], axis=0))
        if len(pair) == 2:
            colors.append(pair)
    if not colors:
        return None
    rgb = np.median(colors, axis=0) / 255
    return np.c_[np.rint(srgb_to_linear(rgb) * 255), [255, 255]].astype("uint8")


def fit_capped_round_end(rows, world, center, axis, length):
    views = [view_sections(row, center, axis, length, world) for row in rows]
    views = [view for view in views if view is not None]
    if len(views) < 2:
        return None
    profile = np.median([v.radii for v in views], axis=0)
    tip, neck, cap = (
        np.median(profile[3:7]),
        np.median(profile[11:15]),
        np.median(profile[-3:]),
    )
    angle = np.arctan2(axis[1], axis[0])
    directions = np.c_[
        np.cos(np.arange(24) * np.pi / 12), np.sin(np.arange(24) * np.pi / 12)
    ]
    supports = [
        np.percentile(v.coordinates @ directions.T, 99.6, axis=0) + 0.4 for v in views
    ]

    def objective(p):
        length, tip, neck, cap, cap_length = p[4:]
        stem, lid = axial_profile(length, tip, neck, cap, cap_length)
        xyz, _ = sample_rings(np.vstack([stem, lid]), length, p[3], p[:3])
        xyz = xyz @ world[:3, :3].T + world[:3, 3]
        errors = []
        for observed, support in zip(views, supports):
            uv, _ = project(observed.row, xyz)
            xy = (uv - observed.origin) @ observed.axes
            errors.extend(0.7 * ((xy @ directions.T).max(axis=0) - support))
            pieces = np.split(xy, [len(stem) * 32])
            bounds = [
                silhouette_width(
                    cv2.convexHull(part.astype("f")).reshape(-1, 2), observed.locations
                )
                for part in pieces
            ]
            low, high = (
                np.min([b[0] for b in bounds], axis=0),
                np.max([b[1] for b in bounds], axis=0),
            )
            valid = np.isfinite(low) & np.isfinite(high)
            measured = np.zeros(len(observed.locations))
            measured[valid] = high[valid] - low[valid]
            middle = observed.midpoints.copy()
            middle[valid] = (high[valid] + low[valid]) / 2
            errors.extend((measured - observed.widths) * 0.65)
            errors.extend((middle - observed.midpoints) * 0.50)
        return errors

    start = np.r_[center, angle, length, tip, neck, cap, 0.14 * length]
    lower = np.r_[
        center - 0.013,
        angle - 0.11,
        0.86 * length,
        0.83 * tip,
        0.85 * neck,
        max(0.88 * cap, 1.12 * neck),
        0.06 * length,
    ]
    upper = np.r_[
        center + 0.013,
        angle + 0.11,
        1.15 * length,
        1.2 * tip,
        1.16 * neck,
        1.2 * cap,
        0.23 * length,
    ]
    best = least_squares(
        objective,
        np.clip(start, lower, upper),
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=1.25,
        diff_step=1e-4,
        max_nfev=90,
    )
    if np.median(np.abs(best.fun)) > 1.5 or best.x[7] <= 1.06 * max(best.x[5:7]):
        return None
    center, angle = best.x[:3], best.x[3]
    length, tip, neck, cap, cap_length = best.x[4:]
    stem, lid = axial_profile(length, tip, neck, cap, cap_length)
    _, basis = sample_rings(stem, length, angle, center)

    def revolve(points):
        solid = trimesh.creation.revolve(points, sections=64)
        solid.vertices = (
            solid.vertices[:, [2, 0, 1]] - [length / 2, 0, 0]
        ) @ basis.T + center
        return solid

    mesh = revolve(np.vstack([stem, lid]))
    components = [
        revolve(np.vstack([stem, [0, stem[-1, 1]]])),
        revolve(np.vstack([[0, lid[0, 1]], lid])),
    ]
    material = photo_palette(views, world, center, basis[:, 0], length, cap_length)
    if material is None:
        return None
    shaft = (mesh.triangles_center - center) @ basis[
        :, 0
    ] < length / 2 - cap_length - 1e-6
    mesh.visual.face_colors = material[(~shaft).astype(int)]
    radial_profile = np.interp(
        np.linspace(0, length, 21),
        np.r_[stem[:, 1], lid[:, 1]],
        np.r_[stem[:, 0], lid[:, 0]],
    )
    return (
        mesh,
        {
            "shape": "tapered_circular_shaft_with_rounded_end_and_flat_cap",
            "length_m": length,
            "width_m": 2 * cap,
            "tip_shaft_diameter_m": 2 * tip,
            "cap_side_shaft_diameter_m": 2 * neck,
            "cap_diameter_m": 2 * cap,
            "cap_length_m": cap_length,
            "axis": basis[:, 0].tolist(),
            "center": center.tolist(),
            "cap_sign": 1,
            "radial_profile_m": radial_profile.tolist(),
            "median_residual_px": float(np.median(np.abs(best.fun))),
            "cameras": [v.row["camera"] for v in views],
        },
        components,
    )
