"""Fit a free rolling assembly to an upright surface and export passive MuJoCo bearings."""

import json
import shutil
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import mujoco
import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import QhullError
from scipy.spatial.transform import Rotation

from hybrid_surface import write_obj
from structure_operator_dispatch import compile_required_operators
from tracking_spec import write_json


def numbers(v):
    return " ".join(f"{n:.9g}" for n in v)


def clusters(mesh):
    """Find disconnected ground-contact patches around the periphery, without a spoke count."""
    v = np.unique(mesh.vertices.round(6), axis=0)
    h = mesh.extents[2]
    xy = mesh.bounds.mean(axis=0)[:2]
    low = v[
        (v[:, 2] < v[:, 2].min() + 0.097 * h)
        & (np.linalg.norm(v[:, :2] - xy, axis=1) > 0.28 * max(mesh.extents[:2]))
    ]
    if not len(low):
        raise ValueError("No peripheral wheel patches near the supporting plane")
    pixels = np.floor((low[:, :2] - low[:, :2].min(axis=0)) / (0.012 * h)).astype(int)
    grid = np.zeros(pixels.max(axis=0) + 5, bool)
    grid[tuple((pixels + 2).T)] = True
    labels, count = ndimage.label(ndimage.binary_dilation(grid, iterations=2))
    ids = labels[tuple((pixels + 2).T)]
    patches = [low[ids == i] for i in range(1, count + 1) if (ids == i).sum() >= 8]
    if len(patches) < 3:
        raise ValueError(
            "Need at least three distinct wheel support patches for this mobile base"
        )
    return patches


def support_transform(mesh):
    patches = clusters(mesh)
    points = np.array(
        [
            np.r_[np.median(p[:, :2], axis=0), np.quantile(p[:, 2], 0.03)]
            for p in patches
        ]
    )
    center = points.mean(axis=0)
    normal = np.linalg.svd(points - center)[2][-1]
    normal *= np.sign(normal[2])
    if (
        normal[2] < 0.95
        or np.max(np.abs((points - center) @ normal)) > mesh.extents[2] * 0.025
    ):
        raise ValueError("Wheel patches do not support a common floor")
    T = trimesh.geometry.align_vectors(normal, [0, 0, 1])
    T[:3, 3] = -T[:3, :3] @ center
    return T


def infer_casters(mesh, patches):
    h = mesh.extents[2]
    specs = []
    for i, p in enumerate(
        sorted(patches, key=lambda p: np.arctan2(*np.mean(p[:, :2], axis=0)[::-1]))
    ):
        # The lower outline constrains the tire footprint. The upper patch constrains trail.
        floor = p[:, 2].min()
        low = p[p[:, 2] < floor + 0.044 * h]
        if len(low) < 5:
            raise ValueError("Insufficient wheel outline")
        center = np.median(low[:, :2], axis=0)
        upper = p[p[:, 2] >= np.quantile(p[:, 2], 0.75)]
        off = np.median(upper[:, :2], axis=0) - center
        radius = np.clip(
            np.max(np.ptp(low[:, :2], axis=0)) * 0.48, 0.018 * h, 0.045 * h
        )
        if np.linalg.norm(off) < 0.1 * radius:
            off = -center
        direction = off / np.linalg.norm(off)
        axis = np.r_[-direction[1], direction[0], 0]
        width = np.clip(np.ptp(low[:, :2] @ axis[:2]), 0.65 * radius, 1.6 * radius)
        trail = np.clip(np.linalg.norm(off), 0.35 * radius, 0.85 * radius)
        pivot = np.r_[center + trail * direction, 3.05 * radius]
        name = f"caster_{i + 1:02d}"
        specs.append(
            dict(
                kind="caster_assembly",
                id=name,
                base="base",
                fork=f"{name}_fork",
                wheel=f"{name}_wheel",
                swivel_axis=[0, 0, 1],
                rolling_axis=axis.tolist(),
                pivot=pivot.tolist(),
                center=[*center, radius],
                radius_m=float(radius),
                width_m=float(width),
            )
        )
    return specs


def rod(start, end, radius):
    return trimesh.creation.cylinder(
        radius=radius, sections=24, segment=np.array([start, end])
    )


def beveled_spoke(rings):
    """Loft the observed tapered sections with radiused edges on the visual shell."""
    rings = np.asarray(rings).reshape(-1, 4, 3)
    t = np.arange(16) * 2 * np.pi / 16
    xy = np.sign(np.cos(t)) * abs(np.cos(t)) ** 0.48
    z = np.sign(np.sin(t)) * abs(np.sin(t)) ** 0.48
    shell = (
        rings.mean(axis=1)[:, None]
        + (rings[:, 1] - rings[:, 0])[:, None] * xy[None, :, None] / 2
        + (rings[:, 3] - rings[:, 0])[:, None] * z[None, :, None] / 2
    )
    from orbit_visual_parts import grid_faces

    faces = grid_faces(len(rings), len(t), True)
    edge = np.arange(1, len(t) - 1)
    cap = np.c_[np.zeros_like(edge), edge + 1, edge]
    mesh = trimesh.Trimesh(
        shell.reshape(-1, 3),
        np.vstack([faces, cap, cap[:, ::-1] + (len(rings) - 1) * len(t)]),
    )
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def caster_visuals(center, axis, radius, width, fork):
    """Round the rotating tread and attach the stationary shroud to the swivel fork."""
    transform = trimesh.geometry.align_vectors([0, 0, 1], axis)
    transform[:3, 3] = center
    half = width / 2
    profile = [
        [0, -half],
        [radius * 0.72, -half],
        [radius * 0.90, -half * 0.90],
        [radius * 0.98, -half * 0.64],
        [radius, -half * 0.32],
        [radius, half * 0.32],
        [radius * 0.98, half * 0.64],
        [radius * 0.90, half * 0.90],
        [radius * 0.72, half],
        [0, half],
    ]
    tire = trimesh.creation.revolve(profile, sections=40, transform=transform)
    # Rotate a closed radial cross section over the visible crown of the tire.
    # The shroud follows the fork around the vertical pivot while the tread rolls below it.
    angle = 2.4
    start = trimesh.transformations.rotation_matrix(-angle / 2, axis)[
        :3, :3
    ] @ np.array([0.0, 0.0, 1.0])
    basis = np.eye(4)
    basis[:3, :3] = np.column_stack([start, np.cross(axis, start), axis])
    basis[:3, 3] = center
    profile = [
        [radius * 1.02, -half * 1.04],
        [radius * 1.08, -half * 1.04],
        [radius * 1.13, -half * 0.8],
        [radius * 1.13, half * 0.8],
        [radius * 1.08, half * 1.04],
        [radius * 1.02, half * 1.04],
        [radius * 1.02, -half * 1.04],
    ]
    shell = trimesh.creation.revolve(profile, angle=angle, sections=24, transform=basis)
    return tire, trimesh.util.concatenate([fork, shell])


def convex(points):
    return trimesh.convex.convex_hull(points)


def upper_parts(mesh):
    h = mesh.extents[2]
    pts = mesh.triangles_center
    use = (
        (pts[:, 2] > 0.33 * h)
        & (pts[:, 2] < 0.65 * h)
        & (mesh.face_normals[:, 2] > 0.75)
    )
    if use.sum() < 10:
        raise ValueError("Cannot fit upper rotating platform from the surface")
    p, w = pts[use], mesh.area_faces[use]
    # Area-weighted robust top plane, lowered by an effective cushion thickness.
    A = np.c_[p[:, :2], np.ones(len(p))]
    weights = w.copy()
    for _ in range(6):
        coef = np.linalg.lstsq(
            A * np.sqrt(weights[:, None]), p[:, 2] * np.sqrt(weights), rcond=None
        )[0]
        weights = w / np.maximum(0.014 * h, np.abs(p[:, 2] - A @ coef))
    normal = np.r_[-coef[:2], 1]
    normal /= np.linalg.norm(normal)
    origin = np.array([0, 0, coef[2] - 0.065 * h])
    top = mesh.slice_plane(origin, normal)
    import manifold3d as mf

    plain = trimesh.Trimesh(mesh.vertices, mesh.faces)
    solid = mf.Manifold(
        mf.Mesh(plain.vertices.astype("float32"), plain.faces.astype("uint32"))
    )
    clipped = solid.trim_by_plane(normal, float(normal @ origin)).to_mesh()
    cm = trimesh.Trimesh(clipped.vert_properties[:, :3], clipped.tri_verts)
    cap_faces = np.max(np.abs((cm.triangles - origin) @ normal), axis=1) < h * 1e-5
    if not cap_faces.any():
        raise ValueError("Failed to close underside of the rotating platform")
    cap = cm.submesh([cap_faces], append=True)
    # Horizontal bands avoid a single convex shell filling the space in front of the backrest.
    # In the armrest band, keep separated left/right/rear patches as individual hulls.
    pieces = []
    for a, b in [
        (-0.01, 0.10),
        (0.095, 0.17),
        (0.165, 0.24),
        (0.235, 0.33),
        (0.325, 1.1),
    ]:
        band = cm.slice_plane(origin + normal * a * h, normal).slice_plane(
            origin + normal * b * h, -normal
        )
        if not len(band.faces):
            continue
        for chunk in band.split(only_watertight=False):
            if len(chunk.vertices) >= 4 and max(chunk.extents) > 0.02 * h:
                try:
                    hull = convex(chunk.vertices)
                    if hull.volume > h**3 * 1e-7:
                        pieces.append(hull)
                except QhullError:
                    continue
    return top, cap, pieces, float(origin[2])


def cylinder_info(start, end, radius):
    start, end = np.array(start), np.array(end)
    rot = Rotation.from_matrix(
        trimesh.geometry.align_vectors([0, 0, 1], end - start)[:3, :3]
    ).as_quat()
    return dict(
        type="cylinder",
        pos=numbers((start + end) / 2),
        quat=numbers(rot[[3, 0, 1, 2]]),
        size=numbers([radius, np.linalg.norm(end - start) / 2]),
    )


def build(root, settings):
    if settings.get("operator") != "caster_assembly":
        raise ValueError("Specify a supported rolling assembly operator")
    folder = root / "asset"
    geo = folder / "geometry"
    geo.mkdir(parents=True)
    mesh = trimesh.load(root / "surface/mesh.glb", force="mesh", process=False)
    transform = support_transform(mesh)
    mesh.apply_transform(transform)
    patches = clusters(mesh)
    specs = infer_casters(mesh, patches)
    top, cap, hulls, seat_z = upper_parts(mesh)
    fit = settings.get("visual_fit")
    if fit:
        from orbit_visual_parts import fit_visual

        top, image, report = fit_visual(root, fit, transform)
        cap = None
        image.save(geo / "upper.png")
        write_json(folder / "visual_fit.json", report)
    h = mesh.extents[2]
    frame = np.eye(4).tolist()
    parts = []
    geometry = {}
    visuals = {}
    colors = {
        "base": [53, 52, 51, 255],
        "upper": [38, 37, 41, 255],
        "fork": [48, 47, 47, 255],
        "wheel": [36, 36, 37, 255],
    }
    densities = {"upper": 170, "base": 920, "fork": 820, "wheel": 950}

    def add(name, role, visual, shapes):
        geometry[name] = (role, shapes)
        visuals[name] = visual
        parts.append(
            dict(name=name, rest_transform=frame, visual=f"geometry/{name}.obj")
        )

    def rods(items):
        return trimesh.util.concatenate([rod(*item) for item in items]), [
            cylinder_info(*item) for item in items
        ]

    spoke_z = np.median([s["pivot"][2] for s in specs]) + 0.056 * h
    hub = [0, 0, spoke_z]
    pedestal = (hub, [0, 0, seat_z], 0.026 * h)
    base_meshes = [rod(*pedestal)]
    base_shapes = [cylinder_info(*pedestal)]
    observed = np.unique(mesh.vertices.round(6), axis=0)
    for s in specs:
        # Fit transverse spoke sections between the measured wheel station and the hub.
        mount = np.asarray(s["pivot"])
        direction = mount[:2] / np.linalg.norm(mount[:2])
        side = np.array([-direction[1], direction[0]])
        along = observed[:, :2] @ direction / np.linalg.norm(mount[:2])
        cross = observed[:, :2] @ side
        rings = []
        for t in (0.0, 0.35, 0.70, 1.0):
            expected_z = (1 - t) * spoke_z + t * mount[2]
            nearby = (
                (abs(along - t) < 0.085)
                & (abs(cross) < 0.033 * h)
                & (abs(observed[:, 2] - expected_z) < 0.036 * h)
            )
            width, thickness = (0.021 - 0.008 * t) * h, (0.015 - 0.006 * t) * h
            if 0 < t < 1 and nearby.sum() >= 6:
                width = np.clip(
                    np.quantile(abs(cross[nearby]), 0.75), 0.012 * h, 0.030 * h
                )
                thickness = np.clip(
                    np.ptp(np.quantile(observed[nearby, 2], [0.20, 0.80])) / 2,
                    0.007 * h,
                    0.018 * h,
                )
                expected_z = np.median(observed[nearby, 2])
            for lateral, vertical in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                rings.append(
                    np.r_[
                        mount[:2] * t + lateral * width * side,
                        expected_z + vertical * thickness,
                    ]
                )
        spoke = convex(np.array(rings))
        id_ = s["id"] + "_spoke"
        spoke.export(geo / f"{id_}.obj")
        base_meshes.append(beveled_spoke(rings) if fit else spoke)
        base_shapes.append(dict(type="mesh", mesh=id_))
    add("base", "base", trimesh.util.concatenate(base_meshes), base_shapes)
    upper_shapes = []
    for i, g in enumerate(hulls):
        path = f"upper_collision_{i:02d}"
        g.export(geo / f"{path}.obj")
        upper_shapes.append(dict(type="mesh", mesh=path))
    add("upper", "upper", top, upper_shapes)
    for s in specs:
        center, pivot, axis = map(
            np.asarray, [s["center"], s["pivot"], s["rolling_axis"]]
        )
        r, width = s["radius_m"], s["width_m"]
        half = axis * width / 2
        fork_rods = []
        for sign in (-1, 1):
            side = sign * axis * (width / 2 + 0.13 * r)
            fork_rods.append((pivot, center + side, 0.17 * r))
        fork, fork_shapes = rods(fork_rods)
        if fit:
            tire, fork = caster_visuals(center, axis, r, width, fork)
        else:
            tire, _ = rods([(center - half, center + half, r)])
        add(s["fork"], "fork", fork, fork_shapes)
        # Crown the tread. Full-width flat contact artificially locks the yaw bearing.
        wheel_shapes = [
            cylinder_info(center - half * 0.28, center + half * 0.28, r),
            cylinder_info(center - half, center - half * 0.28, r * 0.95),
            cylinder_info(center + half * 0.28, center + half, r * 0.95),
        ]
        add(s["wheel"], "wheel", tire, wheel_shapes)
    joints = [
        dict(
            name="upper_swivel",
            type="revolute" if settings.get("upper_swivel") else "fixed",
            parent="base",
            child="upper",
            origin=[0, 0, seat_z],
            axis=[0, 0, 1],
        )
    ]
    if settings.get("upper_swivel"):
        joints[0]["continuous"] = True
    plan = dict(
        root="base",
        base_mode="free",
        frame={"meters_per_unit": 1, "up": "Z"},
        parts=parts,
        joints=joints,
        features=specs,
        assembled_visual="asset.glb",
    )
    write_json(folder / "structure_input.json", plan)
    path, report = compile_required_operators(folder / "structure_input.json")
    plan = json.loads(path.read_text())
    write_json(folder / "structure_plan.json", plan)
    # Keep reports relocatable in the downloadable asset.
    report["structure_plan"] = "structure_plan.json"
    write_json(folder / "operator_dispatch.json", report)
    scene = trimesh.Scene()
    if not fit:
        shutil.copy2(root / "surface/basecolor.png", geo / "upper.png")
    shutil.copy2(root / "surface/evidence.json", folder / "reconstruction.json")
    for name, v in visuals.items():
        if name == "upper":
            write_obj(
                geo / "upper.obj",
                v.vertices,
                v.faces,
                v.vertex_normals,
                v.visual.uv,
                v.faces,
            )
        else:
            v.visual.face_colors = colors[geometry[name][0]]
            v.export(geo / f"{name}.obj")
        scene.add_geometry(v, node_name=name, geom_name=name)
    if cap is not None:
        cap.visual.face_colors = colors["upper"]
        cap.export(geo / "underside.obj")
        scene.add_geometry(cap, node_name="underside", geom_name="underside")
    scene.apply_transform(
        trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    )
    scene.export(folder / "asset.glb")
    write_simulation(
        folder, plan, geometry, densities, colors, settings.get("rolling_resistance")
    )


def write_simulation(
    folder, plan, geometry, densities, colors, rolling_resistance=None
):
    resistance = rolling_resistance or {}
    rolling_m = float(resistance.get("wheel_floor_rolling_m", 0))
    bearing_friction = {
        feature[part]: float(resistance.get(parameter, 0))
        for feature in plan["features"]
        if feature["kind"] == "caster_assembly"
        for part, parameter in (
            ("fork", "caster_swivel_nm"),
            ("wheel", "caster_roll_nm"),
        )
    }
    if any(
        not np.isfinite(value) or value < 0
        for value in (rolling_m, *bearing_friction.values())
    ):
        raise ValueError("Rolling and bearing friction must be finite and nonnegative")
    floor_friction = [0.8, 0.003, rolling_m if rolling_m else 0.0002]
    root = ET.Element("mujoco", model="rolling_assembly")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(
        root, "option", timestep=".002", integrator="implicitfast", cone="elliptic"
    )
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="rgb", type="2d", file="geometry/upper.png")
    ET.SubElement(asset, "material", name="surface", texture="rgb", specular=".12")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 -2 3", dir="0 0.5 -1", directional="true")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="4 4 .1",
        rgba=".8 .81 .82 1",
        contype="1",
        conaffinity="2",
        friction=numbers(floor_friction),
    )
    bodies = {"base": ET.SubElement(world, "body", name="base", pos="0 0 .002")}
    ET.SubElement(bodies["base"], "freejoint", name="free_base")
    for j in plan["joints"]:
        child = j["child"]
        body = ET.SubElement(bodies[j["parent"]], "body", name=child)
        bodies[child] = body
        if j["type"] == "revolute":
            damping = ".035" if child == "upper" else ".00015"
            dry_friction = bearing_friction.get(child, 0)
            friction_attr = {"frictionloss": str(dry_friction)} if dry_friction else {}
            ET.SubElement(
                body,
                "joint",
                name=j["name"],
                type="hinge",
                limited="false",
                axis=numbers(j["axis"]),
                pos=numbers(j["origin"]),
                damping=damping,
                **friction_attr,
            )
    for name, (role, shapes) in geometry.items():
        body = bodies[name]
        for visual in (
            [name, "underside"]
            if role == "upper" and (folder / "geometry/underside.obj").exists()
            else [name]
        ):
            ET.SubElement(
                asset,
                "mesh",
                name=visual,
                file=f"geometry/{visual}.obj",
                inertia="shell",
            )
            props = (
                {"material": "surface"}
                if visual == "upper"
                else {"rgba": numbers(np.array(colors[role]) / 255)}
            )
            ET.SubElement(
                body,
                "geom",
                name=f"visual_{visual}",
                type="mesh",
                mesh=visual,
                contype="0",
                conaffinity="0",
                group="2",
                density="0",
                **props,
            )
        for i, shape in enumerate(shapes):
            if shape["type"] == "mesh":
                id_ = shape["mesh"]
                ET.SubElement(asset, "mesh", name=id_, file=f"geometry/{id_}.obj")
            ET.SubElement(
                body,
                "geom",
                name=f"collision_{name}_{i}",
                group="3",
                density=str(densities[role]),
                contype="2",
                conaffinity="3",
                condim="6" if role == "wheel" and rolling_m > 0 else "4",
                friction=numbers(
                    [
                        0.75,
                        0.002,
                        rolling_m if role == "wheel" and rolling_m else 0.0001,
                    ]
                ),
                **shape,
            )
    ET.indent(root)
    ET.ElementTree(root).write(folder / "asset.xml", encoding="utf-8")
    m = mujoco.MjModel.from_xml_path(str(folder / "asset.xml"))
    props = {
        name: dict(
            mass_kg=float(m.body(name).mass[0]),
            center_of_mass_m=m.body(name).ipos.tolist(),
            principal_inertia_kg_m2=m.body(name).inertia.tolist(),
            principal_axes_quat_wxyz=m.body(name).iquat.tolist(),
        )
        for name in bodies
    }
    write_json(
        folder / "physics.json",
        dict(
            method="integrated component collision volumes at effective density",
            assumptions="Approximate material and fill, wheel radii and hidden fork trail. No measured mass or friction.",
            density_kg_m3=densities,
            friction_slide_torsion_roll=[0.75, 0.002, 0.0001],
            mujoco_wheel_floor={
                "contact_dimension": 6 if rolling_m else 4,
                "sliding": floor_friction[0],
                "torsional_m": floor_friction[1],
                "rolling_m": rolling_m,
                "bearing_friction_nm": {
                    joint["name"]: bearing_friction[joint["child"]]
                    for joint in plan["joints"]
                    if joint["child"] in bearing_friction
                },
            },
            parts=props,
            total_mass_kg=float(m.body_mass.sum()),
        ),
    )


def verify(root):
    folder = root / "asset"
    m = mujoco.MjModel.from_xml_path(str(folder / "asset.xml"))
    plan = json.loads((folder / "structure_plan.json").read_text())
    d = mujoco.MjData(m)
    wheels = plan["features"]

    # Test mechanical clearance over a full revolution before applying ground load.
    d.qpos[2] += 0.10
    for angle in np.linspace(0.0, 2 * np.pi, 73):
        d.qpos[m.jnt_qposadr[m.jnt_type == mujoco.mjtJoint.mjJNT_HINGE]] = angle
        mujoco.mj_forward(m, d)
        if any(c.dist < -1e-5 for c in d.contact):
            raise ValueError(
                "Wheel or upper body intersects the chassis during the 360 degree sweep"
            )
    mujoco.mj_resetData(m, d)
    floor = m.geom("floor").id

    def step(n):
        max_pen = 0.0
        for _ in range(n):
            mujoco.mj_step(m, d)
            if any(floor not in c.geom and c.dist < -1e-5 for c in d.contact):
                raise ValueError("Unexpected contact between mobile links")
            max_pen = max(
                max_pen,
                max((-c.dist for c in d.contact if floor in c.geom), default=0.0),
            )
        if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
            raise ValueError("Unstable MuJoCo integration")
        return float(max_pen)

    depth = step(600)
    wheel_names = {s["wheel"] for s in wheels}
    supported = {
        m.body(m.geom_bodyid[g]).name
        for c in d.contact
        if floor in c.geom
        for g in c.geom
    } & wheel_names
    if len(supported) < 3 or np.linalg.norm(d.qvel[:3]) > 0.015:
        raise ValueError(f"Unstable starting wheel support: {supported}")
    origin = d.qpos[:3].copy()
    before = d.qpos.copy()
    # Push through the chassis. No driving torque is applied to any wheel or fork.
    d.xfrc_applied[m.body("base").id, :2] = m.body_mass.sum() * np.array([1.4, 0.55])
    depth = max(depth, step(600))
    d.xfrc_applied[:] = 0
    depth = max(depth, step(500))
    travel = float(np.linalg.norm(d.qpos[:2] - origin[:2]))
    movement = {}
    for s in wheels:
        movement[s["id"]] = {}
        for suffix in ("roll", "swivel"):
            j = m.joint(f"{s['id']}_{suffix}")
            if j.limited[0]:
                raise ValueError("Unexpected bearing travel limit")
            ix = j.qposadr[0]
            movement[s["id"]][suffix] = float(abs(d.qpos[ix] - before[ix]))
    if (
        travel < 0.04
        or min(v["roll"] for v in movement.values()) < 0.2
        or max(v["swivel"] for v in movement.values()) < 0.1
    ):
        raise ValueError(f"Insufficient passive rolling response: {travel}, {movement}")
    angle = None
    if any(
        j["name"] == "upper_swivel" and j["type"] == "revolute" for j in plan["joints"]
    ):
        # Separate seat sweep from the unactuated caster experiment.
        mujoco.mj_resetData(m, d)
        j = m.joint("upper_swivel")
        for _ in range(1800):
            d.qfrc_applied[j.dofadr[0]] = np.clip(
                (3 - d.qvel[j.dofadr[0]]) * 0.6, -2, 2
            )
            depth = max(depth, step(1))
        angle = float(d.qpos[j.qposadr[0]])
        if j.limited[0] or angle < 2 * np.pi or not np.isfinite(d.qpos).all():
            raise ValueError("Seat failed the continuous rotation test")
    if depth > 0.003:
        raise ValueError(f"Excessive floor penetration {depth}")
    write_json(
        root / "validation.json",
        dict(
            status="passed",
            unloaded_sweep_degrees=360,
            initial_supported_wheels=sorted(supported),
            chassis_travel_m=travel,
            wheel_joint_motion_rad=movement,
            upper_relative_rotation_rad=angle,
            max_test_floor_penetration_m=depth,
        ),
    )


def package(root):
    folder = root / "asset"
    with ZipFile(root / "asset.zip", "w", compression=ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(folder))
        for p in sorted((root / "usdcraft").rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(root / "usdcraft"))
        z.write(root / "validation.json", "validation.json")
