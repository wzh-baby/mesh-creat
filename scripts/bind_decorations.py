"""Place printed color on existing USD visual triangles using a second UV set."""

import os
import shutil
from pathlib import Path

import numpy as np
import trimesh
from pxr import Sdf, UsdGeom, UsdShade, Vt
from scipy.spatial import cKDTree

from export_rigid import bake_visual, write_obj
from visual_roles import scene_surfaces


def prepare_print(source, matrix, folder):
    vertices, faces, normals, uv, indices, texture, info = bake_visual(
        source, reduce=False
    )
    if not info["texture_only"]:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    points = vertices @ matrix[:3, :3].T + matrix[:3, 3]
    normals = normals @ np.linalg.inv(matrix[:3, :3])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-30)
    texture.save(folder / "surface.png")
    write_obj(folder / "surface.obj", points, faces, normals, uv, indices)
    scene = trimesh.load(source, force="scene", process=False)
    decals = [
        m.triangles @ matrix[:3, :3].T + matrix[:3, 3]
        for _, m, decorative in scene_surfaces(scene)
        if decorative
    ]
    triangles = np.concatenate((points[faces], *decals))
    return dict(
        image=folder / "surface.png",
        tree=cKDTree(triangles.mean(axis=1)),
        triangles=triangles,
        uv=uv[indices],
        painted=np.asarray(info["painted_faces"]),
        count=len(faces),
    )


def bind_print(stage, link, data, meters, packaged):
    """Keep existing shaders, UVs and geometry for all unpainted meshes."""
    path = Path(stage.GetRootLayer().realPath)
    texture = data["image"]
    if packaged:
        dest = path.parent / "printed-textures" / (link.GetName() + ".png")
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(texture, dest)
        texture = dest
    asset = Sdf.AssetPath(os.path.relpath(texture, path.parent))
    cache = UsdGeom.XformCache()
    visuals = link.GetChild("Visuals")
    meshes = [
        p
        for p in stage.Traverse()
        if p.IsA(UsdGeom.Mesh) and p.GetPath().HasPrefix(visuals.GetPath())
    ]
    for index, prim in enumerate(meshes):
        mesh = UsdGeom.Mesh(prim)
        matrix, _ = cache.ComputeRelativeTransform(prim, link)
        xform = np.asarray(matrix).T
        points = (
            np.asarray(mesh.GetPointsAttr().Get()) @ xform[:3, :3].T + xform[:3, 3]
        ) * meters
        if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
            raise ValueError(
                f"Cannot transfer printed color to nontriangular USD mesh {prim.GetPath()}"
            )
        triangles = points[
            np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        ]
        _, ids = data["tree"].query(triangles.mean(axis=1))
        delta = triangles[:, :, None, :] - data["triangles"][ids, None, :, :]
        dist = np.linalg.norm(delta, axis=-1)
        if dist.min(axis=2).max() > max(2e-6, np.ptp(points, axis=0).max() * 2e-5):
            raise ValueError(
                f"Print transfer cannot verify USD triangles on {prim.GetPath()}"
            )
        structural = ids < data["count"]
        if not structural.all():
            if structural.any():
                # Preserve face-indexed material and normal assignments on a mixed mesh.
                existing = mesh.GetHoleIndicesAttr().Get() or []
                mesh.CreateHoleIndicesAttr().Set(
                    sorted(set(existing) | set(np.flatnonzero(~structural).tolist()))
                )
            else:
                stage.RemovePrim(prim.GetPath())
                if stage.GetPrimAtPath(prim.GetPath()):
                    stage.GetPrimAtPath(prim.GetPath()).SetActive(False)
                continue
        if not np.isin(ids[structural], data["painted"]).any():
            continue
        face_uv = np.zeros((len(ids), 3, 2), dtype=np.float32)
        face_uv[structural] = data["uv"][
            ids[structural, None], dist[structural].argmin(axis=2)
        ]
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "printUV", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        )
        st.Set(Vt.Vec2fArray.FromNumpy(face_uv.reshape(-1, 2)))
        original = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        matpath = link.GetPath().AppendChild(f"PrintedMaterial_{index}")
        material = UsdShade.Material.Define(stage, matpath)
        if original:
            material.GetPrim().GetReferences().AddInternalReference(original.GetPath())
        shader = material.ComputeSurfaceSource()[0]
        if not shader:
            shader = UsdShade.Shader.Define(stage, matpath.AppendChild("Preview"))
            shader.CreateIdAttr("UsdPreviewSurface")
            material.CreateSurfaceOutput().ConnectToSource(
                shader.ConnectableAPI(), "surface"
            )
        reader = UsdShade.Shader.Define(stage, matpath.AppendChild("PrintCoordinates"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("printUV")
        tex = UsdShade.Shader.Define(stage, matpath.AppendChild("PrintedColor"))
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(asset)
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        )
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
