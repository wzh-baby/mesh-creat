"""Author and validate a compound, single-body USDZ asset."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np


def collision_hulls(vertices, faces):
    import coacd
    import open3d as o3d
    import trimesh

    extent = np.ptp(vertices, axis=0).max()
    origin = vertices.mean(axis=0)
    geometry = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector((vertices - origin) / extent),
        o3d.utility.Vector3iVector(faces),
    )
    geometry.remove_duplicated_vertices().remove_duplicated_triangles()
    geometry.remove_degenerate_triangles().remove_unreferenced_vertices()
    if len(geometry.triangles) > 12_000:
        geometry = geometry.simplify_quadric_decimation(12_000)
    points, triangles = np.asarray(geometry.vertices), np.asarray(geometry.triangles)
    mesh = trimesh.Trimesh(vertices=points, faces=triangles, process=False)
    hull = mesh.convex_hull
    if mesh.is_volume and mesh.volume >= hull.volume * .985:
        return [(hull.vertices * extent + origin, hull.faces)]

    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(points, triangles), threshold=.05, max_convex_hull=32,
                           preprocess_resolution=40, resolution=1500, mcts_nodes=10,
                           mcts_iterations=40, decimate=True, max_ch_vertex=128)
    if not parts:
        raise RuntimeError("Convex decomposition produced no collision geometry.")
    return [(points * extent + origin, indices) for points, indices in parts]


def author_mesh(stage, path, vertices, faces):
    from pxr import Gf, UsdGeom, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertices, dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces, dtype=np.int32).ravel()))
    mesh.CreateExtentAttr([Gf.Vec3f(*vertices.min(0).tolist()), Gf.Vec3f(*vertices.max(0).tolist())])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return mesh


def bind_color(stage, mesh, filename):
    from pxr import Sdf, UsdShade

    path = "/Asset/Material"
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path + "/PBR")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.72)
    texture = UsdShade.Shader.Define(stage, path + "/BaseColor")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + filename))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    st = UsdShade.Shader.Define(stage, path + "/UV")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv = st.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv)
    rgb = texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def create_rigid_usdz(output, vertices, faces, normals, face_uv, meters_per_unit):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils, Vt

    colliders = collision_hulls(vertices, faces)
    with TemporaryDirectory(dir=output.parent) as temp:
        directory = Path(temp)
        texture = output.with_suffix(".png")
        shutil.copyfile(texture, directory / texture.name)
        layer = directory / "model.usdc"
        stage = Usd.Stage.CreateNew(str(layer))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit if meters_per_unit is not None else 1)
        body = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
        body.SetCustomDataByKey("scaleSource", "canonical_unmeasured" if meters_per_unit is None else "supplied")
        UsdPhysics.RigidBodyAPI.Apply(body)
        stage.SetDefaultPrim(body)
        visual = author_mesh(stage, "/Asset/Visual", vertices, faces)
        visual.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
        visual.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        st = UsdGeom.PrimvarsAPI(visual).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        )
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(face_uv.reshape(-1, 2), dtype=np.float32)))
        bind_color(stage, visual, texture.name)
        group = UsdGeom.Xform.Define(stage, "/Asset/Collisions")
        group.CreatePurposeAttr(UsdGeom.Tokens.guide)
        for index, (points, triangles) in enumerate(colliders):
            collider = author_mesh(stage, f"/Asset/Collisions/Hull_{index:02d}", points, triangles).GetPrim()
            UsdPhysics.CollisionAPI.Apply(collider).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(collider).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        stage.GetRootLayer().Save()
        del stage
        if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(layer)), str(output)):
            raise RuntimeError(f"USDZ packaging failed for {output.name}.")


def inspect_rigid_usdz(path):
    from pxr import Usd, UsdPhysics, UsdUtils

    path = str(Path(path).resolve())
    stage = Usd.Stage.Open(path)
    prims = list(stage.Traverse())
    bodies = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(bodies) != 1 or any(p.IsA(UsdPhysics.Joint) or p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in prims):
        raise ValueError("The USDZ must have one rigid body and zero joints.")
    body = UsdPhysics.RigidBodyAPI(bodies[0])
    if not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get():
        raise ValueError("The single rigid body must be dynamic.")
    parsed = UsdPhysics.UsdPhysicsLoadStageFromPrimRange(stage, [stage.GetDefaultPrim().GetPath()])
    shapes = [shape for kind, (_, values) in parsed.items() if str(kind).endswith("Shape") for shape in values]
    if not shapes or any(shape.rigidBody != bodies[0].GetPath() for shape in shapes):
        raise ValueError("All collision shapes must belong to the single rigid body.")
    if UsdUtils.ComputeAllDependencies(path)[2]:
        raise ValueError("USDZ contains unresolved asset references.")
    return len(shapes)
