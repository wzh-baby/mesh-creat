"""Estimate rigid mass properties, compile the shared USDCraft model and validate a drop."""

import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import trimesh
from tracking_spec import write_json

ROOT = Path(__file__).resolve().parents[1]


def estimate(mesh, density=1000.0, shell_thickness=None):
    # Sensor data establishes shape and scale. Material, contents and contact are priors.
    if mesh.is_volume and shell_thickness is None:
        mass = mesh.volume * density
        center = mesh.center_mass
        inertia = mesh.moment_inertia * density
        model = "uniform density inside closed reconstructed surface"
        thickness = None
    else:
        thickness = shell_thickness if shell_thickness is not None else 0.0015
        model = "uniform thin shell over reconstructed surface"
        tri = mesh.triangles
        weights = mesh.area_faces * density * thickness
        mass = weights.sum()
        center = np.average(tri.mean(axis=1), axis=0, weights=weights)
        tri = tri - center
        sums = tri.sum(axis=1)
        second = (
            np.einsum("i,ij,ik->jk", weights, sums, sums)
            + np.einsum("i,inj,ink->jk", weights, tri, tri)
        ) / 12
        inertia = np.eye(3) * second.trace() - second
    if mass <= 0 or not np.all(np.linalg.eigvalsh(inertia) > 0):
        raise ValueError("Invalid mass properties for the measured surface")
    return {
        "mass_kg": float(mass),
        "center_of_mass_m": center.tolist(),
        "inertia_kg_m2": inertia.tolist(),
        "coordinate_frame": "body, Z up, metres",
        "static_friction": 0.45,
        "dynamic_friction": 0.35,
        "restitution": 0.08,
        "assumptions": {
            "distribution": model,
            "density_kg_m3": density,
            "shell_thickness_m": thickness,
            "contact": "generic dry contact prior",
            "source": "model estimates; no mass, material or contact measurements",
        },
    }


def values(numbers):
    return " ".join(format(v, ".14g") for v in numbers)


def write_mjcf(asset, props):
    root = ET.Element("mujoco", model="observed_rigid")
    add = ET.SubElement
    add(root, "option", timestep=".001", integrator="implicitfast")
    library = add(root, "asset")
    add(library, "texture", name="color", type="2d", file="visual.png")
    add(library, "material", name="photo", texture="color")
    add(library, "mesh", name="visual", file="visual.obj", inertia="shell")
    world = add(root, "worldbody")
    add(world, "geom", name="floor", type="plane", size="1 1 .01")
    body = add(world, "body", name="body", pos="0 0 .05")
    add(body, "freejoint")
    tensor = np.asarray(props["inertia_kg_m2"])
    add(
        body,
        "inertial",
        pos=values(props["center_of_mass_m"]),
        mass=str(props["mass_kg"]),
        fullinertia=values(tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
    )
    add(
        body,
        "geom",
        type="mesh",
        mesh="visual",
        material="photo",
        group="2",
        quat=".70710678118655 .70710678118655 0 0",
        contype="0",
        conaffinity="0",
    )
    for hull in sorted((asset / "collision").glob("*.obj")):
        add(library, "mesh", name=hull.stem, file="collision/" + hull.name)
        add(
            body,
            "geom",
            type="mesh",
            mesh=hull.stem,
            group="3",
            rgba=".3 .6 .6 0",
            priority="1",
            friction=values([props["dynamic_friction"], 0.002, 0.0001]),
        )
    path = asset / "model.xml"
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    np.testing.assert_allclose(model.body_mass[1], props["mass_kg"], rtol=1e-6)
    for _ in range(6):
        for _ in range(1800):
            mujoco.mj_step(model, data)
        if data.ncon and np.max(np.abs(data.qvel)) <= 0.05:
            break
    if (
        not np.isfinite(data.qpos).all()
        or not data.ncon
        or np.max(abs(data.qvel)) > 0.05
    ):
        raise ValueError("Rigid drop did not settle in contact with the floor")
    return {
        "drop_s": float(data.time),
        "final_contacts": data.ncon,
        "peak_final_speed": float(np.max(abs(data.qvel))),
    }


def run(folder, overrides=None):
    asset = folder / "asset"
    asset.mkdir(exist_ok=True)
    for name in (
        "visual.glb",
        "visual.obj",
        "visual.obj.mtl",
        "visual.png",
        "fit.json",
    ):
        shutil.copy2(folder / "metric" / name, asset / name)
    raw = trimesh.load(asset / "visual.glb", force="mesh", process=False)
    welded = trimesh.Trimesh(raw.vertices, raw.faces, process=True)
    zup = welded.copy()
    zup.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    if not zup.is_volume:
        from adaptive_collision import as_mesh, solid

        closed = solid(zup)
        if not closed.is_empty() and closed.volume() > 0:
            zup = as_mesh(closed)
    overrides = dict(overrides or {})
    props = estimate(
        zup,
        overrides.pop("density_kg_m3", 1000.0),
        overrides.pop("shell_thickness_m", None),
    )
    props.update(overrides)
    if overrides:
        props["assumptions"]["contact"] = (
            "user parameters over generic dry contact prior"
        )
    write_json(asset / "physics.json", props)
    sdk = ROOT / "third_party/USDCraft"
    compiled = folder / "physics/compiled"
    compiled.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        meshes = stage / "assets/meshes"
        meshes.mkdir(parents=True)
        welded.export(
            meshes / "visual.obj", include_texture=False, include_normals=False
        )
        shutil.copy2(asset / "physics.json", stage / "physics.json")
        shutil.copy2(ROOT / "scripts/usdcraft_rigid_model.py", stage / "model.py")
        subprocess.run(
            [
                sdk / ".venv/bin/usdcraft",
                "compile",
                stage / "model.py",
                "--output",
                compiled,
                "--repo-root",
                sdk,
                "--no-render",
            ],
            check=True,
        )
    inventory = folder / "physics-interaction/collision/collision_plan.json"
    subprocess.run(
        [
            os.environ.get("MESH_PYTHON", sys.executable),
            ROOT / "scripts/bind_collision_assets.py",
            compiled,
            inventory,
        ],
        check=True,
    )
    tree = ET.parse(compiled / "model.urdf")
    link = tree.find("link")
    link.find("visual/geometry/mesh").set("filename", "visual.obj")
    collisions = link.findall("collision/geometry/mesh")
    if not collisions:
        raise ValueError("No adaptive collision meshes in compiled URDF")
    (asset / "collision").mkdir(exist_ok=True)
    for item in collisions:
        original = compiled / item.get("filename")
        local = Path("collision") / original.name
        shutil.copy2(original, asset / local)
        item.set("filename", local.as_posix())
    ET.indent(tree)
    tree.write(asset / "model.urdf", encoding="utf-8", xml_declaration=True)
    subprocess.run(
        [
            os.environ.get("MESH_PYTHON", sys.executable),
            ROOT / "scripts/raw_rigid_usd.py",
            compiled / "model.usdz",
            asset,
        ],
        check=True,
    )
    write_json(
        asset / "validation.json",
        dict(colliders=len(collisions), **write_mjcf(asset, props)),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), json.loads(sys.argv[2]) if len(sys.argv) > 2 else None)
