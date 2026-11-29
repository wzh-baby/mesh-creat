"""USDCraft model template driven by the validated rolling assembly's MJCF."""

import json
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from sdk import (
    ArticulatedObject,
    AssetContext,
    BaseMode,
    Cylinder,
    Inertia,
    Inertial,
    Mesh,
    MotionLimits,
    MotionProperties,
    Origin,
    RigidBodyProperties,
)

assets = AssetContext.from_script(__file__)
plan = json.loads((assets.root / "structure_plan.json").read_text())
properties = json.loads((assets.root / "physics.json").read_text())
xml = ET.parse(assets.root / "asset.xml")
object_model = ArticulatedObject(
    "rolling_assembly", assets=assets, base_mode=BaseMode.FLOATING
)
object_model.physics_material(
    "dry_contact", static_friction=0.75, dynamic_friction=0.65, restitution=0.05
)
anchors = {
    plan["root"]: np.zeros(3),
    **{j["child"]: np.array(j["origin"]) for j in plan["joints"]},
}
for name, props in properties["parts"].items():
    anchor = anchors[name]
    rotation = Rotation.from_quat(
        np.roll(props["principal_axes_quat_wxyz"], -1)
    ).as_matrix()
    inertia = rotation @ np.diag(props["principal_inertia_kg_m2"]) @ rotation.T
    part = object_model.part(
        name,
        inertial=Inertial(
            props["mass_kg"],
            Inertia(*inertia[np.triu_indices(3)]),
            Origin(xyz=tuple(np.array(props["center_of_mass_m"]) - anchor)),
        ),
        rigid_body=RigidBodyProperties(
            physics_material="dry_contact", collision_approximation="convexHull"
        ),
    )
    for geom in xml.find(f".//body[@name='{name}']").findall("geom"):
        pos = np.fromstring(geom.get("pos", "0 0 0"), sep=" ") - anchor
        quat = np.fromstring(geom.get("quat", "1 0 0 0"), sep=" ")
        pose = Origin(
            xyz=tuple(pos),
            rpy=tuple(Rotation.from_quat(np.roll(quat, -1)).as_euler("xyz")),
        )
        if geom.get("type") == "mesh":
            shape = Mesh(filename=assets.mesh_ref(geom.get("mesh") + ".obj"))
        else:
            r, half = np.fromstring(geom.get("size"), sep=" ")
            shape = Cylinder(radius=r, length=2 * half)
        part.visual(
            shape,
            origin=pose,
            name=geom.get("name"),
            collidable=geom.get("group") == "3",
        )
for j in plan["joints"]:
    params = {}
    if j["type"] == "revolute":
        joint_xml = xml.find(f".//joint[@name='{j['name']}']")
        friction = joint_xml.get("frictionloss")
        params = dict(
            axis=tuple(j["axis"]),
            limit=MotionLimits(effort=15.0, velocity=150.0),
            dynamics=MotionProperties(
                damping=float(joint_xml.get("damping")),
                friction=float(friction) if friction is not None else None,
            ),
        )
    object_model.joint(
        j["name"],
        "continuous" if j.get("continuous") else j["type"],
        j["parent"],
        j["child"],
        origin=Origin(xyz=tuple(anchors[j["child"]] - anchors[j["parent"]])),
        **params,
    )
