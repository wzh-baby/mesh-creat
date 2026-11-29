"""Review metric textured assets and exercise an observed insertion using delivered colliders."""

import json
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import trimesh
from calibrated_targets import project
from scipy.spatial.transform import Rotation
from tracking_spec import write_json


def observed_path(receiver, sheet, rack_fit, slender):
    world = np.asarray(rack_fit["world_from_asset"])
    holes = np.asarray(sheet["holes"])
    length = slender["length_m"]
    radius = np.median(slender["radial_profile_m"])
    samples = []
    angles = 2 * np.pi * np.arange(18) / 18
    circle = radius * np.c_[np.cos(angles), np.sin(angles)]
    for row in receiver["views"] + receiver["verification_views"]:
        image = cv2.imread(row["rgb"])
        final = cv2.imread(row["final_rgb"])
        x, y, w, h = cv2.boundingRect(cv2.imread(row["mask"], 0))
        pad = int(max(w, h) * 0.55)
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        roi = np.s_[y0 : y + h + pad, x0 : x + w + pad]
        delta = cv2.absdiff(
            cv2.GaussianBlur(image[roi], (3, 3), 0),
            cv2.GaussianBlur(final[roi], (3, 3), 0),
        ).max(2)
        changed = (delta > 23).astype("uint8")
        # Restrict to the receiver and the space directly above it.
        outline = np.asarray(sheet["outline"])
        swept = np.vstack(
            [
                np.c_[outline, np.full(4, sheet["top_z"] + height)]
                for height in (0, length)
            ]
        )
        uv, _ = project(row, swept @ world[:3, :3].T + world[:3, 3])
        region = np.zeros_like(changed)
        cv2.fillConvexPoly(
            region, cv2.convexHull(np.rint(uv - [x0, y0]).astype("int32")), 1
        )
        changed *= region
        samples.append((row, changed, [x0, y0]))

    def score(index, height, tilt):
        x, y, _r = holes[index]
        base = np.array([x, y, sheet["top_z"]])
        pts = np.vstack(
            [
                np.c_[circle, np.zeros(len(circle))] + base + v
                for v in ([0, 0, 0], np.r_[tilt, 1] * height)
            ]
        )
        pts = pts @ world[:3, :3].T + world[:3, 3]
        ious = []
        for row, changed, offset in samples:
            xy, _ = project(row, pts)
            raster = np.zeros_like(changed)
            cv2.fillConvexPoly(
                raster, cv2.convexHull(np.rint(xy - offset).astype("int32")), 1
            )
            ious.append(np.sum(raster & changed) / max(1, np.sum(raster | changed)))
        return np.median(ious)

    heights = np.linspace(length * 0.12, length * 0.93, 22)
    score0, idx, exposed = max(
        (score(i, h, [0, 0]), i, h) for i in range(len(holes)) for h in heights
    )
    from scipy.optimize import minimize

    best = minimize(
        lambda a: -score(idx, a[0], a[1:]),
        [exposed, 0, 0],
        bounds=[(length * 0.05, length), (-0.12, 0.12), (-0.12, 0.12)],
        method="Powell",
    )
    if max(-best.fun, score0) < 0.32:
        raise ValueError("Release images do not resolve the insertion site")
    if -best.fun < score0:
        return idx, exposed, np.zeros(2), score0
    return idx, best.x[0], best.x[1:], -best.fun


def insertion_scene(output, rack, tube, sheet, slender, site):
    import mujoco

    index, exposed, tilt, agreement = site
    hole = np.asarray(sheet["holes"][index])
    top = sheet["top_z"]
    bottom = sheet["base_z"]
    axis = np.r_[tilt, 1.0]
    axis /= np.linalg.norm(axis)
    tip_axis = np.asarray(slender["axis"]) * slender["cap_sign"]
    rot = Rotation.align_vectors(axis[None], tip_axis[None])[0]
    center = np.asarray(slender["center"])
    length = slender["length_m"]
    depth = length - exposed
    root = ET.Element("mujoco", model="observed_insertion")
    sub = ET.SubElement
    sub(root, "option", gravity="0 0 -9.81", timestep=".001")
    library = sub(root, "asset")
    world = sub(root, "worldbody")
    sub(world, "geom", name="floor", type="plane", size="1 1 .01")
    fmt = lambda a: " ".join(f"{v:.12g}" for v in a)
    for label, folder in [("receiver", rack), ("insert", tube)]:
        scene = ET.parse(folder / "asset/model.xml")
        for item in scene.findall("asset/*"):
            item.set("name", label + "_" + item.get("name"))
            if item.get("file"):
                item.set("file", folder.name + "/asset/" + item.get("file"))
            if item.get("texture"):
                item.set("texture", label + "_" + item.get("texture"))
            library.append(item)
        body = scene.find("worldbody/body")
        body.set("name", label)
        for geom in body.findall("geom"):
            for field in ("mesh", "material"):
                if geom.get(field):
                    geom.set(field, label + "_" + geom.get(field))
        if label == "receiver":
            body.remove(body.find("freejoint"))
            body.set("pos", fmt([0, 0, -bottom]))
        world.append(body)
    q = rot.as_quat()[[3, 0, 1, 2]]

    def pose(xy, penetration):
        return np.r_[
            np.r_[xy, top - bottom]
            + axis * (length / 2 - penetration)
            - rot.apply(center),
            q,
        ]

    body.set("pos", fmt(pose(hole[:2], depth)[:3]))
    body.set("quat", fmt(q))
    path = output / "insertion.xml"
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    rack_id = model.body("receiver").id
    probe_id = model.body("insert").id

    def contact(xy, penetration):
        data.qpos[:] = pose(xy, penetration)
        mujoco.mj_forward(model, data)
        return min(
            [0.0]
            + [
                c.dist
                for c in data.contact
                if {model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]}
                == {rack_id, probe_id}
            ]
        )

    depths = np.linspace(-0.002, depth, max(21, int(depth / 0.0008)))
    penetrations = [contact(hole[:2], d) for d in depths]
    # The solid control is the point of maximal distance from the observed rims
    # in the local neighborhood of the insertion.
    holes = np.asarray(sheet["holes"])
    outline = np.asarray(sheet["outline"], "f")
    grid = (
        np.stack(
            np.meshgrid(np.linspace(-3, 3, 47), np.linspace(-3, 3, 47)), axis=-1
        ).reshape(-1, 2)
        * hole[2]
        + hole[:2]
    )
    room = (
        np.linalg.norm(grid[:, None] - holes[None, :, :2], axis=2) - holes[:, 2]
    ).min(1)
    room = np.minimum(
        room, [cv2.pointPolygonTest(outline, tuple(p), True) for p in grid]
    )
    solid = grid[room.argmax()]
    blocked = min(contact(solid, d) for d in depths)
    # Tolerance corresponds to roughly one input pixel at typical working distance.
    tolerance = 0.001
    report = {
        "hole_index": int(index),
        "hole_center_m": hole[:2].tolist(),
        "opening_radius_m": hole[2],
        "release_mask_iou": agreement,
        "exposed_length_m": exposed,
        "observed_insertion_depth_m": depth,
        "axis": axis.tolist(),
        "sampled_depths": len(depths),
        "worst_interference_m": -min(penetrations),
        "solid_control_xy_m": solid.tolist(),
        "solid_control_interference_m": -blocked,
        "tolerance_m": tolerance,
        "passed": min(penetrations) >= -tolerance and blocked < -tolerance,
    }
    write_json(output / "insertion-validation.json", report)
    if not report["passed"]:
        raise ValueError(f"Measured insertion failed: {report}")
    return report


def orthographic(folder):
    from bake_asset_photos import source_paint
    from photo_bake import raster

    m = trimesh.load(folder / "asset/visual.glb", force="mesh", process=False)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    bg = (244, 244, 242)
    panels = []
    paint = source_paint(m)
    for title, axes in [("Front", [0, 2, 1]), ("Side", [1, 2, 0]), ("Top", [0, 1, 2])]:
        verts = m.vertices[:, axes].copy()
        verts[:, 1] *= -1
        center = (verts.max(0) + verts.min(0)) / 2
        verts -= center
        # Reserve the top label and a margin in all three views.
        scale = 255 / max(m.extents)
        xy = verts[:, :2] * scale + [192, 165]
        # The exported Y-up model faces +Z, which is -Y after conversion.
        z = 1 - (-1 if title == "Front" else 1) * verts[:, 2]
        ids, _, weights = raster(xy, z, m.faces, (305, 384))
        img = np.full((305, 384, 3), bg, "uint8")
        valid = ids >= 0
        color, _ = paint(ids[valid], weights[valid], None)
        img[valid] = color[:, :3]
        cv2.putText(
            img,
            title,
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (35, 35, 35),
            1,
            cv2.LINE_AA,
        )
        panels.append(img)
    path = folder / "asset/orthographic.jpg"
    cv2.imwrite(str(path), cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR))
    return path


def section_preview(output, rack, tube, sheet, report):
    np.array(sheet["holes"])
    point = np.array(report["hole_center_m"])
    xmin, xmax = (
        np.array(sheet["outline"])[:, 0].min(),
        np.array(sheet["outline"])[:, 0].max(),
    )
    bottom = sheet["base_z"]
    top = sheet["top_z"]
    show_h = report["exposed_length_m"]
    img = np.full((430, 940, 3), 247, "uint8")
    scale = min(860 / (xmax - xmin), 345 / (top + show_h - bottom + 0.007))

    def pixel(v):
        return np.rint(
            np.c_[(v[:, 0] - xmin) * scale + 40, 390 - (v[:, 2] - bottom) * scale]
        ).astype("int32")

    for path in sorted((rack / "asset/collision").glob("*.obj")):
        m = trimesh.load(path, force="mesh")
        lines = trimesh.intersections.mesh_plane(m, [0, 1, 0], [0, point[1], 0])
        for line in lines:
            a, b = pixel(line)
            cv2.line(img, a, b, (120, 85, 20), 2, cv2.LINE_AA)
    tree = ET.parse(output / "insertion.xml")
    body = tree.find(".//body[@name='insert']")
    q = np.fromstring(body.get("quat"), sep=" ")
    rot = Rotation.from_quat(q[[1, 2, 3, 0]])
    pos = np.fromstring(body.get("pos"), sep=" ") + [0, 0, bottom]
    for path in (tube / "asset/collision").glob("*.obj"):
        m = trimesh.load(path, force="mesh")
        m.vertices = rot.apply(m.vertices) + pos
        for line in trimesh.intersections.mesh_plane(m, [0, 1, 0], [0, point[1], 0]):
            a, b = pixel(line)
            cv2.line(img, a, b, (50, 95, 220), 2, cv2.LINE_AA)
    cv2.putText(
        img,
        "Collision section through observed insertion",
        (28, 34),
        0,
        0.75,
        (42, 42, 42),
        2,
        cv2.LINE_AA,
    )
    path = output / "collision-section.png"
    cv2.imwrite(str(path), img)
    return path


def review_object(output, t):
    folder = output / t["name"]
    orthographic(folder)
    write_json(
        folder / "asset/selected-views.json",
        [
            {
                k: v
                for k, v in r.items()
                if k
                in (
                    "camera",
                    "frame",
                    "id",
                    "purpose",
                    "view_evidence",
                    "rotation_evidence",
                    "relative_in_plane_rotation_deg",
                    "selection_score",
                )
            }
            for r in t["views"] + t.get("verification_views", [])
        ],
    )


def review_pair(output, targets):
    racks = [t for t in targets if (output / t["name"] / "perforations.json").exists()]
    inserts = [t for t in targets if t.get("role") == "transferred"]
    if not racks or not inserts:
        return []
    if len(racks) != 1 or len(inserts) != 1:
        raise ValueError("Ambiguous insertion pair")
    rack = output / racks[0]["name"]
    tube = output / inserts[0]["name"]
    sheet = json.loads((rack / "perforations.json").read_text())
    fit = json.loads((rack / "metric/fit.json").read_text())
    slender = json.loads((tube / "metric/fit.json").read_text()).get("slender_fit")
    if not slender:
        raise ValueError(
            "Cannot resolve insertion axis from transferred object silhouette"
        )
    site = observed_path(racks[0], sheet, fit, slender)
    report = insertion_scene(output, rack, tube, sheet, slender, site)
    return [
        output / "insertion.xml",
        output / "insertion-validation.json",
        section_preview(output, rack, tube, sheet, report),
        release_check(output, tube, sheet, slender, report),
    ]


def release_check(output, tube, sheet, slender, report):
    """Release the free body inside the observed opening; measure support and settling."""
    import mujoco as mj

    model = mj.MjModel.from_xml_path(str(output / "insertion.xml"))
    model.opt.timestep = 0.0001
    model.opt.ccd_tolerance = 1e-10
    model.geom_margin[:] = 0.00008
    model.geom_solref[:] = [0.0005, 1]
    model.geom_solimp[:] = [0.995, 0.999, 0.00012, 0.5, 2]
    data = mj.MjData(model)
    data.qpos[:3] += np.asarray(report["axis"]) * 0.0003
    probe = model.body("insert").id
    receiver = model.body("receiver").id
    worst = final_speed = 0.0
    support = 0.0
    for step in range(10001):
        mj.mj_forward(model, data)
        support = 0.0
        for i, contact in enumerate(data.contact):
            a, b = model.geom_bodyid[contact.geom]
            if probe not in (a, b):
                continue
            worst = max(worst, -contact.dist)
            if receiver in (a, b):
                force = np.zeros(6)
                mj.mj_contactForce(model, data, i, force)
                support += (contact.frame.reshape(3, 3).T @ force[:3])[2] * (
                    1 if b == probe else -1
                )
        if data.time > 0.8:
            final_speed = max(final_speed, np.linalg.norm(data.qvel[:3]))
        if step < 10000:
            mj.mj_step(model, data)
    axis = np.array(slender["axis"]) * slender["cap_sign"]
    local_tip = np.array(slender["center"]) - axis * slender["length_m"] / 2
    rotation = data.xmat[probe].reshape(3, 3)
    tip = data.xpos[probe] + rotation @ local_tip
    top = sheet["top_z"] - sheet["base_z"]
    depth = top - tip[2]
    direction = rotation @ axis
    cross = tip[:2] + direction[:2] * depth / max(direction[2], 1e-9)
    error = np.linalg.norm(cross - report["hole_center_m"])
    weight = -model.body_mass[probe] * model.opt.gravity[2]
    passed = bool(
        worst == 0
        and depth > 0
        and error < report["opening_radius_m"]
        and direction[2] > 0.8
        and final_speed < 0.001
        and abs(weight - support) < weight * 0.02
    )
    result = {
        "passed": passed,
        "final_depth_m": depth,
        "final_support_N": support,
        "weight_N": weight,
        "maximum_penetration_m": worst,
        "final_speed_bound_m_s": final_speed,
        "hole_offset_m": error,
        "duration_s": data.time,
        "contact_margin_m": model.geom_margin[0],
    }
    if not passed:
        raise ValueError(f"Free release failed for {tube.name}: {result}")
    path = output / "release-validation.json"
    write_json(path, result)
    return path
