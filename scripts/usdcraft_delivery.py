"""Package the audited USDCraft export and its photographic surface."""
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from link_alignment import align_link
from tracking_spec import write_json


def read(path):
    return json.loads(path.read_text())


def rigid_preview(folder, asset, link, artifacts, values, collision):
    from raw_rigid_delivery import write_mjcf

    record, = collision["parts"]
    source = trimesh.load(record["source_visual"], force="mesh", process=False)
    to_z = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    link_to_z = to_z @ np.linalg.inv(align_link(source, link, artifacts, collision["meters_per_unit"]))
    inertial = link.find("inertial")
    origin = inertial.find("origin")
    attrs = origin.attrib if origin is not None else {}
    center = np.fromstring(attrs.get("xyz", "0 0 0"), sep=" ")
    basis = link_to_z[:3, :3] @ Rotation.from_euler("xyz", np.fromstring(attrs.get("rpy", "0 0 0"), sep=" ")).as_matrix()
    entry = inertial.find("inertia")
    tensor = np.array([[float(entry.attrib["i" + "".join(sorted((i, j)))]) for j in "xyz"] for i in "xyz"])
    coefficients = {v for k, v in values.items() if k.endswith(".dynamic_friction")}
    if len(coefficients) != 1:
        raise ValueError("A single rigid contact material is needed for the MuJoCo preview")
    props = dict(mass_kg=float(inertial.find("mass").attrib["value"]),
                 center_of_mass_m=trimesh.transform_points([center], link_to_z)[0].tolist(),
                 inertia_kg_m2=(basis @ tensor @ basis.T).tolist(), dynamic_friction=coefficients.pop())
    root = folder / "physics-interaction/collision"
    (asset / "collision").mkdir()
    for index, item in enumerate(record["components"]):
        mesh = trimesh.load(root / item["path"], force="mesh", process=False)
        mesh.apply_transform(to_z).export(asset / "collision" / f"hull-{index:03d}.obj", digits=14)
    return props, write_mjcf(asset, props)


def deliver(folder, overrides):
    physics = folder / "physics"
    manifest = read(physics / "manifest.json")
    report = read(physics / "physics_validation.json")
    record_id = manifest.get("record_id")
    if not record_id or not manifest.get("physics_ok") or not report.get("ok") or manifest.get("status") not in {"physics_validated", "validated"}:
        raise ValueError("USDCraft did not validate this asset")
    values = report["export_values"]
    for key, required in overrides.items():
        candidates = [v["value"] for k, v in report["estimates"].items() if k.split(".")[-1] == key]
        if not candidates or not all(np.isclose(required, value) for value in candidates):
            raise ValueError(f"USDCraft did not honor the specified {key}")
    asset = folder / "asset"
    asset.mkdir()
    artifacts = asset / "usdcraft"
    shutil.copytree(physics / "artifacts", artifacts)
    shutil.copy2(physics / "physics_validation.json", artifacts)
    tree = ET.parse(artifacts / "model.urdf")
    source = folder / "refinement"
    plan = read(folder / "structure/structure_plan.json")
    assembled = (folder / "structure" / plan["assembled_visual"]).resolve()
    shutil.copy2(assembled, asset / "visual.glb")
    if assembled == (source / "visual.glb").resolve():
        for name in ("visual.obj", "visual.obj.mtl", "visual.png"):
            shutil.copy2(source / name, asset / name)
    for path in (source / "fit.json", source / "surface_result.json", folder / "decision/decision.json",
                 folder / "structure/operator_dispatch.json", folder / "perforations.json"):
        if path.exists():
            shutil.copy2(path, asset)
    props = dict(estimator="USDCraft", record_id=record_id, export_values=values, estimates=report["estimates"])
    validation = dict(physics="passed", interaction="passed")
    if plan["mode"] == "rigid_mesh":
        link, = tree.findall("link")
        fields, drop = rigid_preview(folder, asset, link, artifacts, values,
                                     read(folder / "physics-interaction/collision/collision_plan.json"))
        props.update(fields)
        validation.update(drop)
    for element in tree.iter():
        if element.get("filename"):
            element.set("filename", str(Path("usdcraft") / element.attrib["filename"]))
    tree.write(asset / "model.urdf", encoding="utf-8", xml_declaration=True)
    shutil.copy2(artifacts / "model.usdz", asset / "model.usdz")
    write_json(asset / "physics.json", props)
    write_json(asset / "validation.json", validation)
    return record_id
