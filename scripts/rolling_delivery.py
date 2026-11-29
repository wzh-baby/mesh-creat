"""Preserve validated collision geometry, local bearings and photographic material in SDK exports."""

import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils, Vt

from rigid_usd import bind_color
from sam3d_common import ROOT


def export(folder, dest):
    dest.mkdir(parents=True)
    sdk = ROOT / "third_party/USDCraft"
    with TemporaryDirectory(dir=dest) as tmp:
        work = Path(tmp)
        meshes = work / "assets/meshes"
        shutil.copytree(folder / "geometry", meshes)
        for name in ("asset.xml", "physics.json", "structure_plan.json"):
            shutil.copy2(folder / name, work / name)
        shutil.copy2(ROOT / "scripts/usdcraft_rolling_model.py", work / "model.py")
        compiled = work / "compiled"
        subprocess.run(
            [
                sdk / ".venv/bin/usdcraft",
                "compile",
                work / "model.py",
                "--repo-root",
                sdk,
                "--output",
                compiled,
                "--no-render",
            ],
            check=True,
        )
        plan = json.loads((folder / "structure_plan.json").read_text())
        tree = ET.parse(compiled / "model.urdf")
        for link in tree.findall("link"):
            for visual in link.findall("visual"):
                if visual.get("name", "").startswith("collision_"):
                    link.remove(visual)
            for item in link.findall(".//mesh"):
                path = Path(item.get("filename"))
                # Preserve any convex mesh emitted by the SDK separately from the visual.
                if (meshes / path.name).is_file() and (
                    meshes / path.name
                ).read_bytes() == (compiled / path).read_bytes():
                    item.set("filename", "geometry/" + path.name)
                else:
                    out = dest / "sdk_geometry" / path.name
                    out.parent.mkdir(exist_ok=True)
                    shutil.copy2(compiled / path, out)
                    item.set("filename", "sdk_geometry/" + out.name)
        tree.write(dest / "asset.urdf", encoding="utf-8", xml_declaration=True)
        unpacked = work / "usd"
        with ZipFile(compiled / "model.usdz") as z:
            z.extractall(unpacked)
            layer = unpacked / z.namelist()[0]
        stage = Usd.Stage.Open(str(layer))
        tex_name = "observed_upper.png"
        shutil.copy2(meshes / "upper.png", unpacked / tex_name)
        hidden = [
            p.GetPath()
            for p in stage.Traverse()
            if p.GetParent().GetName() == "Visuals"
            and p.GetName().startswith("collision_")
        ]
        for path in hidden:
            stage.RemovePrim(path)
        for p in stage.Traverse():
            if not p.IsA(UsdGeom.Mesh) or "/Visuals/" not in str(p.GetPath()):
                continue
            visual = UsdGeom.Mesh(p)
            if "/visual_upper/" in str(p.GetPath()):
                if not UsdGeom.PrimvarsAPI(visual).GetPrimvar("st").HasValue():
                    raise ValueError(
                        "SDK visual has lost photographic texture coordinates"
                    )
                bind_color(stage, visual, tex_name)
            else:
                visual.CreateDisplayColorAttr(Vt.Vec3fArray([(0.035, 0.033, 0.033)]))
        stage.GetRootLayer().Save()
        if not UsdUtils.CreateNewUsdzPackage(
            Sdf.AssetPath(str(layer)), str(dest / "asset.usdz")
        ):
            raise ValueError("Could not package USDZ")
        stage = Usd.Stage.Open(str(dest / "asset.usdz"))
        prims = list(stage.Traverse())
        expected = {j["name"] for j in plan["joints"] if j.get("continuous")}
        usd = {p.GetName() for p in prims if p.IsA(UsdPhysics.RevoluteJoint)}
        urdf = {
            j.get("name")
            for j in tree.findall("joint")
            if j.get("type") == "continuous"
        }
        if usd != expected or urdf != expected:
            raise ValueError("Continuous bearings differ between the exported formats")
        masses = json.loads((folder / "physics.json").read_text())["parts"]
        for p in prims:
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                if not np.isclose(
                    UsdPhysics.MassAPI(p).GetMassAttr().Get(),
                    masses[p.GetName()]["mass_kg"],
                ):
                    raise ValueError(f"USD mass differs for {p.GetName()}")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
