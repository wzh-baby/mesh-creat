"""Exercise an insertion path and a gravity-supported payload in the exported collision model."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def exercise(xml_path, cavity, open_positions):
    opening = np.asarray(cavity["opening_asset_m"])
    back = np.asarray(cavity["back_asset_m"])
    normal = np.eye(3)["XYZ".index(cavity["face"][1])]
    direction = int(np.argmax(normal))
    across = [i for i in range(3) if i != direction]
    center = opening.mean(0)
    span = np.ptp(opening[:, across], axis=0)
    depth = (center - back.mean(0)) @ normal
    half = float(min(min(span), depth) * 0.13)
    if half <= 0:
        raise ValueError("Invalid probe dimensions")
    target = center - normal * (depth * 0.48)
    # Position the payload above the floor or internal attachment for the drop.
    start = target + normal * (depth * 0.48 + half * 4 + 0.05)
    root = ET.parse(xml_path).getroot()
    compiler = root.find("compiler")
    compiler.set(
        "meshdir", str((Path(xml_path).parent / compiler.get("meshdir", ".")).resolve())
    )
    root.find("option").set("gravity", "0 -9.81 0")
    proxy = ET.SubElement(root.find("worldbody"), "body", name="validation_payload")
    ET.SubElement(proxy, "freejoint", name="payload_pose")
    ET.SubElement(
        proxy,
        "geom",
        name="payload_box",
        type="box",
        size=" ".join([str(half)] * 3),
        mass=".05",
    )
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    jid = model.joint("payload_pose").id
    adr = model.jnt_qposadr[jid]
    vid = model.jnt_dofadr[jid]
    gid = model.geom("payload_box").id

    def contacts():
        return [c for c in data.contact if gid in c.geom]

    def locate(pos):
        data.qpos[adr : adr + 3] = pos
        data.qpos[adr + 3 : adr + 7] = [1, 0, 0, 0]
        data.qvel[vid : vid + 6] = 0
        mujoco.mj_forward(model, data)

    def drive(fraction, hard=False):
        for name, angle in open_positions.items():
            data.ctrl[model.actuator("drive_" + name).id] = angle * fraction
            if hard:
                data.qpos[model.jnt_qposadr[model.joint(name).id]] = angle * fraction

    def path(a, b):
        depths = []
        for s in np.linspace(0, 1, 81):
            locate((1 - s) * a + s * b)
            depths.extend(float(c.dist) for c in contacts())
        return max(0.0, -min(depths, default=0.0))

    drive(1, True)
    insertion = path(start, target)
    for _ in range(750):
        mujoco.mj_step(model, data)
    settled = data.qpos[adr : adr + 3].copy()
    contact_names = {
        model.geom(int(g)).name for c in contacts() for g in c.geom if g != gid
    }
    speed = float(np.linalg.norm(data.qvel[vid : vid + 6]))
    support = bool(
        contact_names
        and speed < 0.02
        and np.all(settled - half >= np.minimum(opening.min(0), back.min(0)) - 0.002)
        and np.all(settled + half <= np.maximum(opening.max(0), back.max(0)) + 0.002)
    )
    worst = 0.0
    close_error = 0.0
    for closing in (True, False):
        for i in range(650):
            f = min(i / 500.0, 1)
            drive(1 - f if closing else f)
            mujoco.mj_step(model, data)
            worst = max(worst, max((-float(c.dist) for c in contacts()), default=0.0))
        if closing:
            close_error = max(
                (
                    abs(float(data.qpos[model.jnt_qposadr[model.joint(n).id]]))
                    for n in open_positions
                ),
                default=0.0,
            )
    retained = float(np.linalg.norm(data.qpos[adr : adr + 3] - settled)) < half
    removal = max(path(settled, target), path(target, start))
    return dict(
        id=cavity["id"],
        status="passed"
        if insertion < 0.001
        and support
        and retained
        and close_error < 0.015
        and worst < 0.001
        and removal < 0.001
        else "failed",
        probe_edge_m=float(2 * half),
        placement_path="81 kinematic samples per segment",
        insertion_penetration_m=insertion,
        settled_center_m=settled.tolist(),
        supported=support,
        supporting_geoms=sorted(contact_names),
        settled_speed=speed,
        close_pose_error=close_error,
        retained=retained,
        closing_penetration_m=worst,
        withdrawal_penetration_m=removal,
    )
