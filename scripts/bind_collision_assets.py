"""Bind verified compiler output to a USDCraft delivery in its exported link frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import trimesh
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils
from rigid_usd import author_mesh
from scipy.spatial import cKDTree
from link_alignment import align_link, transform_points


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collision_properties(prim):
    """Physics settings to transfer to the replacement shapes."""
    return {
        p.GetName(): (p.GetTargets() if isinstance(p, Usd.Relationship) else p.Get())
        for p in prim.GetAuthoredProperties()
        if p.GetName().startswith(
            ("physics:", "physxCollision:", "material:binding:physics")
        )
        and p.GetName() != "physics:approximation"
    }


def bind_stage(path, bodies, prints=None, *, packaged=False):
    stage = Usd.Stage.Open(str(path))
    meters = UsdGeom.GetStageMetersPerUnit(stage)
    links = {
        p.GetCustomDataByKey("usdcraft:partName"): p
        for p in stage.Traverse()
        if p.GetCustomDataByKey("usdcraft:partName")
    }
    expected = {}
    for name, (shapes, source_points) in bodies.items():
        link = links[name]
        # URDF and USD may have different link-local frames. Verify the USD
        # visual geometry before authoring vertices in the URDF link frame.
        cache = UsdGeom.XformCache()
        visuals = link.GetChild("Visuals")
        if not visuals:
            raise ValueError(f"No USD visual frame for {name}")
        points = []
        for prim in Usd.PrimRange(visuals):
            if prim.IsA(UsdGeom.Mesh):
                matrix, _ = cache.ComputeRelativeTransform(prim, link)
                vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                points.append(transform_points(vertices, np.asarray(matrix).T) * meters)
        if not points:
            raise ValueError(f"No USD mesh visual for {name}")
        usd_visual = np.vstack(points)
        tol = max(2e-6, np.ptp(source_points, axis=0).max() * 2e-5)
        if (
            cKDTree(usd_visual).query(source_points)[0].max() > tol
            or cKDTree(source_points).query(usd_visual)[0].max() > tol
        ):
            raise ValueError(f"USD and URDF link frames differ for {name}")
        if prints and name in prints:
            from bind_decorations import bind_print
            bind_print(stage, link, prints[name], meters, packaged)
        old = [p for p in Usd.PrimRange(link) if p.HasAPI(UsdPhysics.CollisionAPI)]
        if not old:
            raise ValueError(f"No source colliders on USD link {name}")
        params = collision_properties(old[0])
        if any(collision_properties(p) != params for p in old[1:]):
            raise ValueError(f"Ambiguous per-shape physics settings on USD link {name}")
        group = link.GetPath().AppendChild("AdaptiveCollisions")
        UsdGeom.Xform.Define(stage, group).CreatePurposeAttr(UsdGeom.Tokens.guide)
        for index, shape in enumerate(shapes):
            dest = group.AppendChild(f"hull_{index:03d}")
            mesh = author_mesh(stage, dest, shape.vertices / meters, shape.faces)
            prim = mesh.GetPrim()
            for api in old[0].GetAppliedSchemas():
                prim.AddAppliedSchema(api)
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(
                UsdPhysics.Tokens.convexHull
            )
            for key, value in params.items():
                prop = old[0].GetProperty(key)
                if isinstance(prop, Usd.Relationship):
                    prim.CreateRelationship(key).SetTargets(value)
                else:
                    prim.CreateAttribute(key, prop.GetTypeName()).Set(value)
            expected[str(dest)] = shape
        for old_path in [prim.GetPath() for prim in old]:
            stage.RemovePrim(old_path)
            inherited = stage.GetPrimAtPath(old_path)
            if inherited:
                inherited.SetActive(False)
    stage.GetRootLayer().Save()
    stage = Usd.Stage.Open(str(path))
    for prim_path, shape in expected.items():
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(prim_path))
        if (
            not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
            or not np.array_equal(
                np.asarray(mesh.GetFaceVertexIndicesAttr().Get()), shape.faces.ravel()
            )
            or not np.array_equal(
                np.asarray(mesh.GetPointsAttr().Get()),
                (shape.vertices / meters).astype("f"),
            )
        ):
            raise ValueError(f"Collision readback failed: {prim_path}")


def bind(artifacts, inventory):
    artifacts, inventory = Path(artifacts).resolve(), Path(inventory).resolve()
    info = json.loads(inventory.read_text())
    if info["mode"] != "adaptive":
        return
    tree = ET.parse(artifacts / "model.urdf")
    links = {link.get("name"): link for link in tree.findall("link")}
    bodies = {}
    prints = {}
    for record in info["parts"]:
        name = record["name"]
        link_name = next(iter(links)) if len(links) == len(info["parts"]) == 1 else name
        link = links[link_name]
        source = Path(record["source_visual"])
        if sha(source) != record["source_visual_sha256"]:
            raise ValueError("Source geometry changed since collision compilation")
        source_mesh = trimesh.load(source, force="mesh", process=False)
        matrix = align_link(source_mesh, link, artifacts, info["meters_per_unit"])
        if record.get("texture_only"):
            from bind_decorations import prepare_print
            dest = Path("assets/printed") / link_name
            baked = prepare_print(source, matrix, artifacts/dest)
            if baked is not None:
                prints[link_name] = baked
                for old_visual in link.findall("visual"):
                    link.remove(old_visual)
                visual = ET.SubElement(link, "visual", name="printed_surface")
                ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename=(dest/"surface.obj").as_posix())
        original = link.findall("collision")
        for item in original:
            link.remove(item)
        shapes = []
        for i, component in enumerate(record["components"]):
            path = inventory.parent / component["path"]
            if sha(path) != component["sha256"]:
                raise ValueError(f"Collision component changed: {path}")
            mesh = trimesh.load(path, force="mesh", process=False)
            mesh.apply_transform(matrix)
            shapes.append(mesh)
            dest = Path("assets/adaptive") / link_name / f"hull-{i:03d}.obj"
            (artifacts / dest).parent.mkdir(parents=True, exist_ok=True)
            mesh.export(artifacts / dest, digits=14)
            item = ET.SubElement(link, "collision", name=f"adaptive_{i:03d}")
            ET.SubElement(
                ET.SubElement(item, "geometry"), "mesh", filename=dest.as_posix()
            )
        bodies[link_name] = (shapes, transform_points(source_mesh.vertices, matrix))
    for layer in ("physics.usdc", "model.usdc", "model_newton.usdc"):
        path = artifacts / "isaac" / layer
        if path.exists():
            bind_stage(path, bodies, prints)
    package = artifacts / "model.usdz"
    with TemporaryDirectory(dir=artifacts) as temp:
        directory = Path(temp)
        with ZipFile(package) as archive:
            root = directory / archive.namelist()[0]
            archive.extractall(directory)
        bind_stage(root, bodies, prints, packaged=True)
        result = directory / "adaptive.usdz"
        if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(root)), str(result)):
            raise ValueError("Failed to package adaptive colliders")
        stage = Usd.Stage.Open(str(result))
        if sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse()) != sum(
            len(shapes) for shapes, _ in bodies.values()
        ):
            raise ValueError("Packaged collider count differs from compiled inventory")
        result.replace(package)
    tree.write(artifacts / "model.urdf", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("inventory", type=Path)
    args = parser.parse_args()
    bind(args.artifacts, args.inventory)
