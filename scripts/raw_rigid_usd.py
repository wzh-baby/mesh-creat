"""Embed the textured visual and full inertia in USDCraft's compiled single-body USDZ."""

import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils, Vt
from rigid_usd import author_mesh, bind_color, inspect_rigid_usdz
from scipy.spatial.transform import Rotation


def run(source, asset):
    props = json.loads((asset / "physics.json").read_text())
    inertia = np.array(props["inertia_kg_m2"])
    diagonal, axes = np.linalg.eigh(inertia)
    axes[:, 0] *= np.linalg.det(axes)
    rotation = Rotation.from_matrix(axes).as_quat()
    mesh = trimesh.load(asset / "visual.glb", force="mesh", process=False)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    output = asset / "model.usdz"
    with TemporaryDirectory(dir=asset) as temp:
        work = Path(temp)
        with ZipFile(source) as archive:
            archive.extractall(work)
            layer = work / archive.namelist()[0]
        stage = Usd.Stage.Open(str(layer))
        (body,) = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if UsdGeom.GetStageMetersPerUnit(stage) != 1 or not np.allclose(
            UsdGeom.XformCache().GetLocalToWorldTransform(body), np.eye(4)
        ):
            raise ValueError("Unexpected compiled body frame")
        mass = UsdPhysics.MassAPI.Apply(body)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*props["center_of_mass_m"]))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*diagonal.tolist()))
        mass.CreatePrincipalAxesAttr(
            Gf.Quatf(float(rotation[3]), Gf.Vec3f(*rotation[:3].tolist()))
        )
        body.GetChild("Visuals").SetActive(False)
        geom = author_mesh(
            stage,
            body.GetPath().AppendChild("TexturedVisual"),
            mesh.vertices,
            mesh.faces,
        )
        geom.CreateNormalsAttr(
            Vt.Vec3fArray.FromNumpy(
                np.ascontiguousarray(mesh.vertex_normals, dtype=np.float32)
            )
        )
        geom.SetNormalsInterpolation("vertex")
        st = UsdGeom.PrimvarsAPI(geom).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        )
        st.Set(
            Vt.Vec2fArray.FromNumpy(
                np.ascontiguousarray(
                    mesh.visual.uv[mesh.faces].reshape(-1, 2), dtype=np.float32
                )
            )
        )
        shutil.copy2(asset / "visual.png", work / "observed-color.png")
        bind_color(stage, geom, "observed-color.png")
        stage.GetRootLayer().Save()
        if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(layer)), str(output)):
            raise ValueError("Failed to package textured rigid body")
    if inspect_rigid_usdz(output) != len(list((asset / "collision").glob("*.obj"))):
        raise ValueError("Packaged collider count does not match inventory")
    stage = Usd.Stage.Open(str(output))
    (body,) = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    mass = UsdPhysics.MassAPI(body)
    np.testing.assert_allclose(mass.GetMassAttr().Get(), props["mass_kg"], rtol=2e-6)
    np.testing.assert_allclose(
        mass.GetCenterOfMassAttr().Get(), props["center_of_mass_m"], atol=1e-8
    )
    quat = mass.GetPrincipalAxesAttr().Get()
    rot = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
    # USD packs the inertia eigenvalues and principal-axis quaternion as float32.
    # Axis rounding mixes large moments into small off-diagonal entries.
    inertia_atol = max(1e-9, 4 * np.finfo(np.float32).eps * diagonal.max())
    np.testing.assert_allclose(
        rot @ np.diag(mass.GetDiagonalInertiaAttr().Get()) @ rot.T,
        inertia,
        atol=inertia_atol,
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
