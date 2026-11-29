"""Attach the delivered visual meshes to the validated contact model."""

import hashlib
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from hybrid_surface import write_obj


def export_visual_model(xml_path, plan, base):
    root = ET.parse(xml_path)
    assets = root.find("asset")
    out = Path(xml_path).parent
    directory = out / "visual"
    directory.mkdir(exist_ok=True)
    scale = " ".join([str(plan.get("frame", {}).get("meters_per_unit", 1.0))] * 3)
    bodies = {b.get("name"): b for b in root.iter("body")}
    for geom in root.iter("geom"):
        geom.set("group", "3")
    hashes = {}
    for index, p in enumerate(plan["parts"]):
        body = bodies[p["name"]]
        scene = trimesh.load_scene(base / p["visual"], process=False)
        for i, node in enumerate(sorted(scene.graph.nodes_geometry)):
            transform, key = scene.graph[node]
            g = scene.geometry[key].copy()
            g.apply_transform(transform)
            name = f"visual_{index}_{i}"
            path = directory / f"{name}.obj"
            mat = getattr(g.visual, "material", None)
            if hasattr(mat, "to_pbr"):
                mat = mat.to_pbr()
            image = getattr(mat, "baseColorTexture", None)
            uv = getattr(g.visual, "uv", None)
            factor = getattr(mat, "baseColorFactor", None)
            rgba = np.ones(4) if factor is None else np.asarray(factor) / 255
            props = {"name": name, "rgba": " ".join(map(str, rgba))}
            if image is not None and uv is not None:
                rgb = image.convert("RGB")
                digest = (rgb.size, hashlib.sha256(rgb.tobytes()).digest())
                if digest not in hashes:
                    tex = name + "_tex"
                    hashes[digest] = tex
                    rgb.save(directory / (tex + ".png"))
                    ET.SubElement(
                        assets,
                        "texture",
                        name=tex,
                        type="2d",
                        file="visual/" + tex + ".png",
                    )
                props.update(texture=hashes[digest])
                write_obj(path, g.vertices, g.faces, g.vertex_normals, uv, g.faces)
                path.with_suffix(".obj.mtl").write_text(
                    f"newmtl surface\nKd 1 1 1\nmap_Kd {hashes[digest]}.png\n"
                )
            else:
                path.write_text(
                    trimesh.exchange.obj.export_obj(g, include_texture=False)
                )
            ET.SubElement(assets, "material", **props)
            meshdir = out / root.find("compiler").get("meshdir", ".")
            ET.SubElement(
                assets,
                "mesh",
                name=name,
                file=os.path.relpath(path, meshdir),
                scale=scale,
                inertia="shell",
            )
            ET.SubElement(
                body,
                "geom",
                type="mesh",
                mesh=name,
                material=name,
                group="2",
                density="0",
                contype="0",
                conaffinity="0",
            )
    path = out / "asset.xml"
    root.write(path, encoding="utf-8")
    before = mujoco.MjModel.from_xml_path(str(xml_path))
    after = mujoco.MjModel.from_xml_path(str(path))
    for attr in ("body_mass", "body_inertia", "jnt_range", "jnt_axis", "jnt_pos"):
        if not np.allclose(
            getattr(before, attr), getattr(after, attr), atol=1e-9, rtol=1e-7
        ):
            raise ValueError("Visual export changed " + attr)
    return path.name
