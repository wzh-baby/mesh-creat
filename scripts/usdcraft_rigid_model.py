"""Fixed USDCraft SDK model for a measured mesh and a rigid parameter record."""

import json
import math

from sdk import (
    ArticulatedObject,
    AssetContext,
    BaseMode,
    Inertia,
    Inertial,
    Mesh,
    Origin,
    RigidBodyProperties,
)

assets = AssetContext.from_script(__file__)
props = json.loads((assets.root / "physics.json").read_text())
tensor = props["inertia_kg_m2"]
object_model = ArticulatedObject(
    "observed_rigid", assets=assets, base_mode=BaseMode.FLOATING
)
object_model.meta["mode"] = "static"
object_model.physics_material(
    "contact",
    **{
        key: props[key]
        for key in ("static_friction", "dynamic_friction", "restitution")
    },
)
body = object_model.part(
    "body",
    inertial=Inertial(
        props["mass_kg"],
        Inertia(
            tensor[0][0],
            tensor[0][1],
            tensor[0][2],
            tensor[1][1],
            tensor[1][2],
            tensor[2][2],
        ),
        Origin(xyz=tuple(props["center_of_mass_m"])),
    ),
    rigid_body=RigidBodyProperties(
        physics_material="contact", collision_approximation="convexHull"
    ),
)
body.visual(
    Mesh(filename=assets.mesh_ref("visual.obj")),
    origin=Origin(rpy=(math.pi / 2, 0, 0)),
    name="surface",
)
