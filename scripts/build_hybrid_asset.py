"""Build rigid or articulated physics around SAM3D surfaces using USDCraft."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from PIL import Image

from hybrid_surface import SourceSurface, bake_texture, rgb_bytes, unwrap, write_obj, write_ply
from validate_hinges import validate_urdf
from hybrid_multiview import validate_contract, resolve_sources, appearance_mode
from hybrid_geometry_quality import enforce as enforce_geometry_quality

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def matrix(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (4, 4) or not np.isfinite(result).all():
        raise ValueError("Expected a finite 4x4 transform.")
    if not np.allclose(result[3], [0, 0, 0, 1]) or np.linalg.det(result[:3, :3]) <= 0:
        raise ValueError("Invalid coordinate transform.")
    return result


def validate_config(config):
    validate_contract(config)
    if config.get("schema_version") != 1:
        raise ValueError("schema_version must be 1.")
    if config.get("base_mode") not in ("floating", "fixed", "kinematic"):
        raise ValueError("Invalid base_mode.")
    parts, joints = config["parts"], config["joints"]
    names = [p["name"] for p in parts]
    if not names or len(set(names)) != len(names) or any(not re.fullmatch("[a-z][a-z0-9_]*", n) for n in names):
        raise ValueError("Parts require unique ASCII identifiers.")
    root = config["root"]
    if root not in names:
        raise ValueError("Missing root part.")
    parents = {}
    joint_names = set()
    for joint in joints:
        if joint["name"] in joint_names or not re.fullmatch("[a-z][a-z0-9_]*", joint["name"]):
            raise ValueError("Invalid or duplicate joint name.")
        joint_names.add(joint["name"])
        parent, child = joint["parent"], joint["child"]
        if parent not in names or child not in names or child in parents or child == root:
            raise ValueError("Invalid joint parent/child.")
        if joint["type"] not in ("revolute", "prismatic", "fixed"):
            raise ValueError("Unsupported joint type.")
        if joint["type"] != "fixed":
            axis = np.asarray(joint["axis"], float)
            if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1):
                raise ValueError("Joint axis must be a unit vector.")
            values = np.array([joint[k] for k in ("lower", "upper", "effort", "velocity", "damping", "friction")])
            if not np.isfinite(values).all() or values[0] >= values[1] or np.any(values[2:] < 0):
                raise ValueError("Invalid joint limits/resistance.")
        parents[child] = parent
    for name in names:
        visited = set()
        node = name
        while node != root:
            if node in visited or node not in parents:
                raise ValueError("Part graph must be a connected tree.")
            visited.add(node)
            node = parents[node]
    mode = appearance_mode(config)
    if mode not in ("whole", "per_part"):
        raise ValueError("visual_mode must be whole or per_part.")
    transforms = [config["source_to_asset"]] if mode == "whole" else [p["visual_to_asset"] for p in parts]
    for transform in transforms:
        scales = np.linalg.svd(matrix(transform)[:3, :3], compute_uv=False)
        if not np.allclose(scales, scales[0], rtol=1e-6):
            raise ValueError("Source alignment must use uniform scale, not shear or shape deformation.")
    if mode == "per_part" and any(not p.get("visual_source") and not p.get("multiview") for p in parts):
        raise ValueError("Per-part mode requires a visual_source for every link.")
    root_part = next(p for p in parts if p["name"] == root)
    if not np.allclose(matrix(root_part["rest_transform"]), np.eye(4)):
        raise ValueError("The root part must define the asset coordinate frame.")
    for part in parts:
        transform = matrix(part["rest_transform"])
        if not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6):
            raise ValueError("Part rest transforms must be rigid.")
        if not part.get("evidence"):
            raise ValueError("Every part needs parameter provenance.")
        contact = np.array([part[k] for k in ("mass_kg", "static_friction", "dynamic_friction", "restitution")])
        if not np.isfinite(contact).all() or contact[0] <= 0 or np.any(contact[1:] < 0) or contact[3] > 1:
            raise ValueError("Invalid mass or contact parameters.")
        if part["static_friction"] < part["dynamic_friction"]:
            raise ValueError("Static friction must be at least dynamic friction.")
    if type(config.get("visual_face_budget", 100000)) is not int or config.get("visual_face_budget", 100000) < 100:
        raise ValueError("visual_face_budget must be at least 100.")


def load_mesh(path):
    return trimesh.load(path, force="scene", process=False).to_mesh()


def world_proxies(config, base):
    if not config.get("structure_mesh"):
        return None
    scene = trimesh.load(base / config["structure_mesh"], force="scene", process=False)
    transform = matrix(config["structure_to_asset"])
    from assembly_geometry_gate import correction_for_node
    result = {}
    owned = set()
    for part in config["parts"]:
        meshes = []
        for node in part["structure_nodes"]:
            if node in owned:
                raise ValueError(f"Structural node assigned twice: {node}")
            owned.add(node)
            local, key = scene.graph[node]
            mesh = scene.geometry[key].copy()
            mesh.apply_transform(transform @ local)
            correction = correction_for_node(config, scene, node)
            if np.linalg.norm(correction) > 1e-12:
                mesh.apply_translation(correction)
            meshes.append(mesh)
        result[part["name"]] = meshes
    return result


def partition(mesh, parts, proxies):
    if len(parts) == 1:
        return np.zeros(len(mesh.faces), dtype=np.int32)
    ownership = [part.get("ownership_rule") for part in parts]
    if all(isinstance(rule, dict) and rule.get("kind") == "axis_threshold" for rule in ownership):
        axes = [np.asarray(rule.get("axis"), dtype=float) for rule in ownership]
        if any(axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-9 for axis in axes):
            raise ValueError("INVALID_AXIS_OWNERSHIP_RULE: axis_threshold requires finite non-zero axes")
        axes = [axis / np.linalg.norm(axis) for axis in axes]
        if not np.allclose(axes[0], axes[1], atol=1e-5) and not np.allclose(axes[0], -axes[1], atol=1e-5):
            raise ValueError("INVALID_AXIS_OWNERSHIP_RULE: all parts must share one axis")
        threshold = ownership[0].get("threshold")
        if type(threshold) not in (int, float) or not np.isfinite(float(threshold)):
            raise ValueError("INVALID_AXIS_OWNERSHIP_RULE: threshold must be finite")
        projection = mesh.triangles_center @ axes[0]
        labels = np.full(len(mesh.faces), -1, dtype=np.int32)
        for index, rule in enumerate(ownership):
            side = rule.get("side", "below" if index == 0 else "above")
            if side == "below":
                mask = projection < float(threshold)
            elif side == "above":
                mask = projection >= float(threshold)
            else:
                raise ValueError("INVALID_AXIS_OWNERSHIP_RULE: side must be below or above")
            labels[mask] = index
        if np.any(labels < 0) or len(np.unique(labels)) != len(parts):
            raise ValueError("WHOLE_MESH_AXIS_PARTITION_FAILED: threshold left an empty or unassigned part")
        return labels
    if proxies is None:
        raise ValueError("WHOLE_MESH_STRUCTURE_PROXIES_REQUIRED: multiple parts need explicit structural ownership proxies.")
    centers = mesh.triangles_center.astype(np.float32)
    distances = []
    for part in parts:
        owned = proxies.get(part["name"], [])
        if not owned:
            raise ValueError(f"WHOLE_MESH_EMPTY_STRUCTURE_PROXY: {part['name']}")
        proxy = trimesh.util.concatenate(owned)
        try:
            from open3d import core
            from hybrid_surface import ray_scene
            distances.append(
                ray_scene(proxy.vertices, proxy.faces)
                .compute_distance(core.Tensor(centers))
                .numpy()
            )
        except Exception:
            # Lightweight environments may not load Open3D's native library.
            # A vertex-envelope fallback keeps ownership deterministic; full
            # runs use the triangle distance above.
            from scipy.spatial import cKDTree
            distances.append(cKDTree(proxy.vertices).query(centers, workers=1)[0])
    labels = np.argmin(distances, axis=0)
    if len(np.unique(labels)) != len(parts):
        raise ValueError("WHOLE_MESH_EMPTY_PART: a structural part received no SAM3D triangles.")
    return labels


def prepare_visuals(config, base, proxies):
    """Load one complete SAM3D surface, then assign its faces to parts.

    Whole-object appearance is the default for articulated assets.  The
    source surface is never replaced by a per-part reconstruction; part
    meshes are views of the same triangles with independently baked textures.
    """
    per_part = appearance_mode(config) == "per_part"
    inputs = [(p["visual_source"], p["visual_to_asset"]) for p in config["parts"]] if per_part else [(config["source_mesh"], config["source_to_asset"])]
    configured_budget = config.get("visual_face_budget")
    budget = None if configured_budget is None else int(configured_budget) // len(inputs)
    meshes, labels, provenance = [], [], []
    for index, (filename, transform) in enumerate(inputs):
        path = (base / filename).resolve()
        surface = SourceSurface(trimesh.load(path, force="scene", process=False).dump())
        vertices, faces = surface.vertices, surface.faces
        if budget is not None and budget >= 100 and len(faces) > budget:
            import open3d as o3d
            reduced = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))
            reduced = reduced.simplify_quadric_decimation(budget)
            vertices, faces = np.asarray(reduced.vertices), np.asarray(reduced.triangles)
        color = surface.project(vertices)
        mesh = trimesh.Trimesh(vertices, faces, vertex_colors=np.rint(np.clip(color, 0, 1)*255).astype(np.uint8), process=False)
        mesh.apply_transform(matrix(transform))
        meshes.append(mesh)
        labels.append(np.full(len(faces), index, dtype=np.int32))
        provenance.append(dict(path=str(path), sha256=digest(path), source_faces=len(surface.faces), output_faces=len(faces)))
    mesh = trimesh.util.concatenate(meshes)
    return mesh, np.concatenate(labels) if per_part else partition(mesh, config["parts"], proxies), provenance


def export_surface(mesh, path, appearance_source=None, appearance_vertices=None):
    surface = SourceSurface([mesh])
    vertices, faces = surface.vertices, surface.faces
    bake_source = appearance_source or surface
    bake_vertices = vertices if appearance_vertices is None else np.asarray(appearance_vertices, dtype=np.float32)
    if bake_vertices.shape != vertices.shape:
        raise ValueError("appearance_vertices must match exported mesh vertices")
    uv, indices, width, height = unwrap(vertices, faces)
    pixels = bake_texture(bake_source, bake_vertices, faces, uv, indices, width, height)
    Image.fromarray(pixels).save(path / "mesh.png")
    normals = trimesh.Trimesh(vertices, faces, process=False).vertex_normals
    write_obj(path / "mesh.obj", vertices, faces, normals, uv, indices)
    color = bake_source.project(bake_vertices)
    rgba = np.c_[rgb_bytes(color[:, :3]), np.rint(color[:, 3] * 255).astype(np.uint8)]
    write_ply(path / "mesh.ply", vertices, faces, rgba, uv[indices])
    return {"faces": len(faces), "vertices": len(vertices), "texture_size": [width, height]}


def local_mass_geometry(name, local_visual, proxies, inverse):
    result = []
    for geometry in proxies[name] if proxies else [local_visual]:
        geometry = geometry.copy()
        if proxies:
            geometry.apply_transform(inverse)
        geometry.merge_vertices(merge_tex=True, merge_norm=True)
        if not geometry.is_volume:
            raise ValueError(f"{name} needs closed geometry for mass integration.")
        result.append(geometry)
    return result


def collider_parts(meshes):
    """Use independent convex components for the supplied closed structural panels."""
    results = []
    for mesh in meshes:
        clean = mesh.copy()
        clean.merge_vertices(merge_tex=True, merge_norm=True)
        for component in clean.split(only_watertight=False):
            hull = component.convex_hull
            if component.is_volume and component.volume / hull.volume >= .97:
                results.append(hull)
            else:
                import coacd
                coacd.set_log_level("error")
                simplified = component
                if len(component.faces) > 12000:
                    import open3d as o3d
                    reduced = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(component.vertices),
                                                        o3d.utility.Vector3iVector(component.faces))
                    reduced = reduced.simplify_quadric_decimation(12000)
                    simplified = trimesh.Trimesh(np.asarray(reduced.vertices), np.asarray(reduced.triangles))
                pieces = coacd.run_coacd(coacd.Mesh(simplified.vertices, simplified.faces),
                                        threshold=.03, max_convex_hull=32, mcts_iterations=40,
                                        decimate=True, max_ch_vertex=128)
                results.extend(trimesh.Trimesh(v, f, process=False) for v, f in pieces)
    if not results or any(not m.is_volume for m in results):
        raise ValueError("Collision decomposition failed.")
    return results


MODEL = '''import json
from pathlib import Path
from sdk import ArticulatedObject, BaseMode, Mesh, Origin, Inertial, Inertia, RigidBodyProperties, MotionLimits, MotionProperties, PhysxJointFriction, TestContext

P = json.loads(Path(__file__).with_name("asset.json").read_text())

def build_object_model():
    model = ArticulatedObject(P["name"], base_mode=BaseMode(P["base_mode"]))
    invisible = model.material("collision_only", rgba=(0,0,0,0))
    links = {}
    for p in P["parts"]:
        name = p["name"]
        model.physics_material(name, static_friction=p["static_friction"],
                               dynamic_friction=p["dynamic_friction"], restitution=p["restitution"])
        I = p["inertia"]
        links[name] = model.part(name, inertial=Inertial(p["mass_kg"],
            Inertia(I[0][0],I[0][1],I[0][2],I[1][1],I[1][2],I[2][2]),
            origin=Origin(xyz=tuple(p["center"]))), rigid_body=RigidBodyProperties(physics_material=name))
        surface = model.material(name+"_surface", texture=p["texture"])
        links[name].visual(Mesh(filename=p["visual"]), material=surface, collidable=False, name=name+"_visual")
        for index, collision in enumerate(p["collisions"]):
            links[name].visual(Mesh(filename=collision), name=name+"_collision_"+str(index),
                               material=invisible, collidable=True)
    for j in P["joints"]:
        kwargs = {}
        if j["type"] != "fixed":
            kwargs.update(axis=tuple(j["axis"]), motion_limits=MotionLimits(lower=j["lower"],
                upper=j["upper"], effort=j["effort"], velocity=j["velocity"]),
                motion_properties=MotionProperties(damping=j["damping"], friction=j["friction"]),
                physx_joint_resistance=PhysxJointFriction.from_breakaway_effort(j["friction"]))
        model.articulation(j["name"], j["type"], links[j["parent"]], links[j["child"]],
                           origin=Origin(xyz=tuple(j["xyz"]), rpy=tuple(j["rpy"])), **kwargs)
    return model

object_model = build_object_model()

def run_tests():
    ctx = TestContext(object_model)
    ctx.check("part count", len(object_model.parts) == len(P["parts"]))
    ctx.check("joint count", len(object_model.articulations) == len(P["joints"]))
    for p in P["parts"]:
        if p.get("joint_support_reason"):
            ctx.allow_isolated_part(p["name"], reason=p["joint_support_reason"])
    return ctx.report()
'''


def package_delivery(work, parts):
    delivery = work/"delivery"
    delivery.mkdir()
    for part in parts:
        source_dir = work/Path(part["visual"]).parent
        destination = delivery/part["name"] if len(parts)>1 else delivery
        destination.mkdir(exist_ok=True)
        for filename in ("mesh.obj", "mesh.obj.mtl", "mesh.png", "mesh.ply"):
            shutil.copy2(source_dir/filename, destination/filename)
    shutil.copy2(work/"usdcraft/model.usdz", delivery/"mesh.usdz")
    shutil.make_archive(str(work/"delivery"), "zip", root_dir=work, base_dir="delivery")


def verify_and_report(output, config):
    if config.get("verify_simulation", True):
        runtime = ROOT/".venv-mujoco-preview/bin/python"
        with (output/"verification.log").open("w") as log:
            result = subprocess.run([str(runtime), str(ROOT/"scripts/verify_hybrid_asset.py"), str(output)],
                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        manifest = json.loads((output/"manifest.json").read_text())
        if result.returncode:
            manifest["status"] = "verification_failed"
            write_json(output/"manifest.json", manifest)
            raise RuntimeError((output/"verification.log").read_text()[-6000:])
        validation = json.loads((output/"validation.json").read_text())
        manifest["status"] = "physics_verified_visual_review" if validation["visual_quality"] == "needs_review" else "physics_verified"
        write_json(output/"manifest.json", manifest)


def build(config_path, override=None):
    from scipy.spatial.transform import Rotation
    from assembly_geometry_gate import prepare as prepare_assembly

    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    validate_config(config)
    base = config_path.parent
    output = Path(override).resolve() if override else (base / config["output"]).resolve()
    if output.exists():
        raise FileExistsError(output)
    config, reconstruction = resolve_sources(config, base, output)
    config, assembly_geometry = prepare_assembly(config, base)
    validate_config(config)
    generated_quality = enforce_geometry_quality(config, base, output)
    proxies = world_proxies(config, base)
    mesh, labels, input_visuals = prepare_visuals(config, base, proxies)
    simplified_quality = enforce_geometry_quality(config, base, output,
        surfaces={p['name']: mesh.submesh([np.flatnonzero(labels == i)], append=True)
                  for i, p in enumerate(config['parts'])}, stage='after_simplification')
    source = input_visuals[0]["path"]
    source_hash = input_visuals[0]["sha256"]
    partitioned = len(config["parts"]) > 1 and appearance_mode(config) == "whole"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        work = Path(temporary)/"asset"
        work.mkdir()
        write_json(work/"reconstruction.json", reconstruction)
        write_json(work/"geometry_quality.json", {"generated": generated_quality, "simplified": simplified_quality})
        parts = []
        for i, part in enumerate(config["parts"]):
            name = part["name"]
            rest = matrix(part["rest_transform"])
            inverse = np.linalg.inv(rest)
            visual = mesh.submesh([np.flatnonzero(labels == i)], append=True)
            visual.apply_transform(inverse)
            directory = work/"assets"/"meshes"/name
            directory.mkdir(parents=True)
            export = export_surface(visual, directory)
            mass_geometry = local_mass_geometry(name, visual, proxies, inverse)
            volume = sum(p.volume for p in mass_geometry)
            density = part["mass_kg"] / volume
            center = sum(p.volume*p.center_mass for p in mass_geometry)/volume
            inertia = np.zeros((3,3))
            for geometry in mass_geometry:
                geometry.density = density
                delta = geometry.center_mass-center
                inertia += geometry.moment_inertia + geometry.mass * (np.dot(delta,delta)*np.eye(3)-np.outer(delta,delta))
            paths = []
            for j, hull in enumerate(collider_parts(mass_geometry)):
                path = directory/f"collision_{j:03}.obj"
                hull.export(path, include_color=False)
                paths.append(str(path.relative_to(work)))
            parts.append({**part, **export, "visual":f"assets/meshes/{name}/mesh.obj", "texture":f"assets/meshes/{name}/mesh.png",
                          "collisions":paths, "center":center.tolist(), "inertia":inertia.tolist(),
                          "inertia_source":"uniform density integration of closed source/proxy meshes"})
        joints = []
        transforms = {p["name"]:matrix(p["rest_transform"]) for p in config["parts"]}
        for joint in config["joints"]:
            relative = np.linalg.inv(transforms[joint["parent"]]) @ transforms[joint["child"]]
            joints.append({**joint, "xyz":relative[:3,3].tolist(),
                           "rpy":Rotation.from_matrix(relative[:3,:3]).as_euler("xyz").tolist()})
        model = {**config, "parts":parts, "joints":joints, "source_mesh":str(source),
                 "source_sha256":source_hash, "input_visuals":input_visuals, "reconstruction":reconstruction,
                 "assembly_geometry":assembly_geometry,
                 "geometry_quality_status": simplified_quality['status'],
                 "source_faces":sum(p["source_faces"] for p in input_visuals),
                 "visual_faces":len(mesh.faces),
                 "structure_sha256":digest(base/config["structure_mesh"]) if proxies else None,
                 "visual_quality_status":"needs_review" if partitioned else "source_preserved",
                 "visual_warnings": (["Whole-mesh partition is an approximate fallback; open boundaries and unseen interiors require per-part reconstruction."] if partitioned else []),
                 "partition_method":"closest structural surface" if partitioned else "explicit per-part surfaces" if len(config["parts"]) > 1 else "single part",
                 "visual_partition_complete":sum(p["faces"] for p in parts)==len(mesh.faces),
                 "validation_scope":"assembly and physics checks; inferred dimensions/joints require observation verification"}
        write_json(work/"asset.json",model)
        mesh.export(work/"sam3d_surface.glb")
        (work/"model.py").write_text(MODEL)
        repo = ROOT/"third_party/USDCraft"
        cmd = [str(repo/".venv/bin/python"), str(ROOT/"scripts/compile_hybrid_sdk.py"), str(work), "--repo",str(repo)]
        with (work/"compile.log").open("w") as log:
            result = subprocess.run(cmd,cwd=repo,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            log_text = (work/"compile.log").read_text()
            output.with_suffix(".failed.log").write_text(log_text)
            raise RuntimeError(log_text[-6000:])
        report = validate_urdf(work/"model.urdf", min_hinges=sum(j["type"]=="revolute" for j in joints))
        if not report["ok"]:
            raise ValueError(report)
        write_json(work/"kinematic_validation.json",report)
        # A renamed directory remains relocatable: all compiled mesh references are relative.
        write_json(work/"manifest.json",{"status":"compiled", "config":config, "source_sha256":source_hash, "input_visuals":input_visuals, "reconstruction":reconstruction,
                   "assembly_geometry":assembly_geometry,
                   "geometry_quality_status":simplified_quality['status'],
                   "part_count":len(parts),"joint_count":len(joints),"visual_partition_complete":model["visual_partition_complete"]})
        package_delivery(work, parts)
        work.rename(output)
    verify_and_report(output, config)
    return output


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--plan",action="store_true")
    args=parser.parse_args()
    if args.plan:
        config=json.loads(args.config.read_text())
        validate_config(config)
        base=args.config.resolve().parent
        output=args.output.resolve() if args.output else (base/config["output"]).resolve()
        _, upstream=resolve_sources(config,base,output,plan=True)
        print(json.dumps({"config":config,"multiview_plan":upstream},ensure_ascii=False,indent=2))
    else:
        print(build(args.config,args.output),flush=True)

if __name__=="__main__":
    main()
