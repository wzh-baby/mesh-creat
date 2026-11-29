"""Fit reviewed revolved profiles and assemble metric plates with open cutouts."""

import cv2
import manifold3d
import numpy as np
import trimesh
from calibrated_targets import project, triangulate
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient


def revolved_mesh(stations, radii, sides):
    profile = np.c_[radii, stations]
    return trimesh.creation.revolve(
        np.vstack([[0, stations[0]], profile, [0, stations[-1]]]), sections=sides
    )


def fit_revolved(rows, review, initial_up):
    """Optimize a round section against calibrated masks and marked axis endpoints."""
    marked = review["axis_pixels"]
    if len(marked) < 2 or set(marked) - {row["camera"] for row in rows}:
        raise ValueError(
            "Reviewed revolution needs axis endpoints in two available cameras"
        )
    axis_rows = [row for row in rows if row["camera"] in marked]
    pixels = [np.asarray(marked[row["camera"]], float) for row in axis_rows]
    base, tip = [triangulate(axis_rows, [p[end] for p in pixels]) for end in range(2)]
    axis = tip - base
    length = np.linalg.norm(axis)
    up = axis / length
    if up @ initial_up < 0.9 or not 0.025 < length < 2:
        raise ValueError(
            "Reviewed revolution axis disagrees with the observation frame"
        )

    evidence = []
    for row in rows:
        mask = cv2.imread(row["mask"], cv2.IMREAD_GRAYSCALE) > 0
        contours, _ = cv2.findContours(
            mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        outline = max(contours, key=cv2.contourArea).reshape(-1, 2)
        outline = outline[:: max(1, len(outline) // 110)]
        field = cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 5)
        field -= cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5)
        evidence.append((row, outline, field))

    fractions = np.array(
        [
            0.0,
            0.022,
            0.076,
            0.22,
            0.4,
            0.56,
            0.62,
            0.68,
            0.74,
            0.80,
            0.86,
            0.925,
            0.96,
            0.983,
            1.0,
        ]
    )
    along = np.unique(np.r_[fractions, np.linspace(0, 1, 52)])
    phase = np.linspace(0, 2 * np.pi, 36, endpoint=False)

    def frame(direction):
        z = direction / np.linalg.norm(direction)
        x = np.cross(z, [0.0, 0.0, 1.0] if abs(z[2]) < 0.9 else [0.0, 1.0, 0.0])
        x /= np.linalg.norm(x)
        return np.column_stack([x, np.cross(z, x), z])

    def residual(params):
        foot, head, radii = params[:3], params[3:6], params[6:]
        direction = head - foot
        basis = frame(direction)
        r = np.interp(along, fractions, radii)
        circles = foot + along[:, None, None] * direction
        circles = (
            circles
            + (
                np.cos(phase)[:, None] * basis[:, 0]
                + np.sin(phase)[:, None] * basis[:, 1]
            )[None]
            * r[:, None, None]
        )
        points = circles.reshape(-1, 3)
        terms = []
        for row, outline, field in evidence:
            uv, _ = project(row, points)
            dist = map_coordinates(field, uv[:, ::-1].T, order=1, mode="nearest")
            terms.extend(0.38 * np.maximum(dist - 0.6, 0))
            terms.extend(cKDTree(uv).query(outline)[0])
        for row, expected in zip(axis_rows, pixels, strict=True):
            actual, _ = project(row, np.vstack([foot, head]))
            terms.extend(((actual - expected) * 0.85).ravel())
        terms.extend(np.diff(radii, n=2) * 260)
        return np.asarray(terms)

    radii = length * np.interp(
        fractions, [0, 0.08, 0.58, 0.73, 1], [0.10, 0.12, 0.12, 0.052, 0.047]
    )
    margin = 0.16 * length
    guess = np.r_[base, tip, radii]
    fit = least_squares(
        residual,
        guess,
        bounds=(
            np.r_[guess[:6] - margin, np.full(len(radii), 0.009 * length)],
            np.r_[guess[:6] + margin, np.full(len(radii), 0.24 * length)],
        ),
        loss="soft_l1",
        f_scale=2,
        diff_step=1e-4,
        max_nfev=48,
    ).x
    base, tip, radii = fit[:3], fit[3:6], fit[6:]
    length = np.linalg.norm(tip - base)
    world = np.eye(4)
    world[:3, :3] = frame(tip - base)
    world[:3, 3] = base
    mesh = revolved_mesh(fractions * length, radii, 80)

    # Merge neighboring rings only while their convex envelope stays within the
    # observed profile tolerance. This keeps the shoulder from covering the neck.
    cells = []
    start = 0
    for stop in range(2, len(fractions) + 1):
        interior = fractions[start + 1 : stop - 1]
        chord = np.interp(
            interior,
            [fractions[start], fractions[stop - 1]],
            [radii[start], radii[stop - 1]],
        )
        if np.any(chord - radii[start + 1 : stop - 1] > 0.00065):
            indices = slice(start, stop - 1)
            cells.append(
                revolved_mesh(
                    fractions[indices] * length, radii[indices], 40
                ).convex_hull
            )
            start = stop - 2
    cells.append(
        revolved_mesh(fractions[start:] * length, radii[start:], 40).convex_hull
    )
    return (
        mesh,
        world,
        cells,
        {
            "profile_z_m": (fractions * length).tolist(),
            "profile_radius_m": radii.tolist(),
            "axis_cameras": [r["camera"] for r in axis_rows],
        },
    )


def lattice_wall(envelope, review):
    """Retain the fitted lips and base, and replace the reviewed wall band with crossed strands."""
    pitch, diameter, slope = [float(review[key]) for key in
                              ("circumferential_pitch_m", "strand_diameter_m", "strand_slope")]
    if not (0 < diameter < pitch / 2 and 0 < slope <= 3):
        raise ValueError("Invalid lattice dimensions")
    lo, hi = envelope.bounds
    height = hi[2] - lo[2]
    z0, z1 = lo[2] + height * np.asarray(review["band_fractions"])
    if not lo[2] < z0 < z1 < hi[2]:
        raise ValueError("Lattice wall band is outside the metric mesh")
    mid = envelope.bounds.mean(0)[:2]
    xyz = envelope.vertices
    heights = np.linspace(z0, z1, 22)
    radii = []
    for z in heights:
        near = abs(xyz[:, 2] - z) < height * 0.035
        if not near.any():
            raise ValueError("No SAM surface in the proposed wall band")
        radii.append(np.percentile(np.linalg.norm(xyz[near, :2] - mid, axis=1), 92))
    mean_radius = np.mean(radii)
    count = round(2 * np.pi * mean_radius / pitch)
    if not 8 <= count <= 200:
        raise ValueError("Unsupported lattice resolution")
    base = envelope.slice_plane([0, 0, z0], [0, 0, -1])
    rim = envelope.slice_plane([0, 0, z1], [0, 0, 1])
    solids = [trimesh.Trimesh(part.vertices, part.faces, process=False) for part in (base, rim)]
    z = np.linspace(z0-diameter/2, z1+diameter/2, max(12, int((z1-z0)/pitch)*2))
    radius = np.interp(z, heights, radii)
    section = np.arange(6) * 2 * np.pi / 6
    indices = np.arange(len(z)*len(section)).reshape(len(z), len(section))
    a, b = indices[:-1], np.roll(indices[:-1], -1, axis=1)
    c, d = a+len(section), b+len(section)
    faces = np.concatenate([np.stack([a,b,c],axis=-1).reshape(-1,3),
                            np.stack([b,d,c],axis=-1).reshape(-1,3)])
    for sign in (-1, 1):
        for start in np.arange(count) * 2 * np.pi / count:
            angle = start + sign*slope*(z-z0)/mean_radius
            radial = np.column_stack((np.cos(angle),np.sin(angle),np.zeros_like(z)))
            center = radial * (radius-diameter/2)[:,None] + np.c_[np.tile(mid,(len(z),1)),z]
            tangent = np.gradient(center,axis=0)
            tangent /= np.linalg.norm(tangent,axis=1)[:,None]
            side = np.cross(tangent,radial)
            side /= np.linalg.norm(side,axis=1)[:,None]
            vertices = center[:,None,:] + diameter/2 * (
                radial[:,None,:]*np.cos(section)[None,:,None] +
                side[:,None,:]*np.sin(section)[None,:,None])
            solids.append(trimesh.Trimesh(vertices.reshape(-1,3),faces,process=False))
    # The contact shell preserves access through the top without resolving submillimetre wire.
    cells = []
    angles = np.linspace(0,2*np.pi,33)
    unit = np.c_[np.cos(angles),np.sin(angles)]
    depth = min(0.04*height, z0-lo[2])
    floor = trimesh.creation.cylinder(radius=radii[0], height=depth, sections=32)
    cells.append(floor.apply_translation([*mid, lo[2]+depth/2]))
    for i in range(32):
        xy, zs = [], []
        for zlevel, r in [(lo[2],radii[0]),(hi[2],radii[-1])]:
            for rad in (r, r-max(diameter,0.018*mean_radius)):
                xy.extend(mid+rad*unit[i:i+2])
                zs.extend([zlevel]*2)
        cells.append(trimesh.convex.convex_hull(np.c_[xy,zs]))
    return trimesh.util.concatenate(solids), cells


def assemble_plates(review):
    """Extrude reviewed plane contours including cutouts, with convex collider pieces."""
    plates, cells = [], []
    for spec in review["plates"]:
        world_from_plate = np.asarray(spec["pose"], float)
        if (
            world_from_plate.shape != (4, 4)
            or not np.allclose(
                world_from_plate[:3, :3].T @ world_from_plate[:3, :3],
                np.eye(3),
                atol=1e-5,
            )
            or not np.isclose(np.linalg.det(world_from_plate[:3, :3]), 1, atol=1e-5)
            or not np.allclose(world_from_plate[3], [0, 0, 0, 1])
        ):
            raise ValueError("A plate must use a rigid right-handed frame")
        thickness = float(spec["thickness_m"])
        polygon = orient(Polygon(spec["outline"], spec.get("holes")), sign=1.0)
        if not polygon.is_valid or polygon.is_empty or thickness <= 0:
            raise ValueError("Invalid reviewed plate polygon or thickness")
        loops = [
            np.asarray(ring.coords[:-1])
            for ring in (polygon.exterior, *polygon.interiors)
        ]
        vertices = np.vstack(loops)
        faces = manifold3d.triangulate(loops)
        plate = trimesh.creation.extrude_triangulation(
            vertices, faces, thickness, transform=world_from_plate
        )
        plates.append(plate)
        # Greedily merge adjacent polygons where a single convex prism is exact.
        regions = [Polygon(vertices[tri]) for tri in faces]
        merged = []
        while regions:
            region = regions.pop()
            for other in regions[:]:
                if not region.touches(other):
                    continue
                union = region.union(other)
                if (
                    union.geom_type == "Polygon"
                    and union.convex_hull.area - union.area < 1e-10
                ):
                    regions.remove(other)
                    regions.append(union)
                    break
            else:
                merged.append(region)
        for region in merged:
            ring = np.asarray(orient(region, sign=1.0).exterior.coords[:-1])
            cells.append(
                trimesh.creation.extrude_triangulation(
                    ring,
                    manifold3d.triangulate([ring]),
                    thickness,
                    transform=world_from_plate,
                ).convex_hull
            )
    mesh = trimesh.boolean.union(plates, engine="manifold")
    if not mesh.is_volume:
        raise ValueError("Reviewed plate assembly has no closed solid")
    return (
        mesh,
        np.asarray(review["world_from_asset"], float),
        cells,
        {
            "plate_count": len(plates),
            "through_cutout_count": sum(
                len(p.get("holes", ())) for p in review["plates"]
            ),
            "measurement": review.get("measurement"),
        },
    )
