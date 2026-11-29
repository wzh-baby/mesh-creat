"""Export a colored GLB as a textured OBJ and rigid USDZ."""

import argparse
import json
import math
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np

SUFFIXES = (".obj", ".obj.mtl", ".png", ".usdz")
TRIANGLE_BUDGET = 100_000
ATLAS_SIZE = 2048
ATLAS_PADDING = 8
BATCH = 131_072


def srgb_to_linear(value):
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def rgb_bytes(value):
    value = np.clip(value, 0, 1)
    srgb = np.where(value <= 0.0031308, 12.92 * value, 1.055 * value ** (1 / 2.4) - .055)
    return np.rint(srgb * 255).astype(np.uint8)


def ray_scene(vertices, triangles):
    from open3d import core, t

    scene = t.geometry.RaycastingScene()
    scene.add_triangles(core.Tensor(np.ascontiguousarray(vertices, dtype=np.float32)),
                        core.Tensor(np.ascontiguousarray(triangles, dtype=np.uint32)))
    return scene


def barycentric(uv):
    return np.column_stack((1 - uv.sum(axis=1), uv))


def texture_sampler(mesh):
    import cv2

    material = mesh.visual.material
    if hasattr(material, "to_pbr"):
        material = material.to_pbr()
    factor = getattr(material, "baseColorFactor", None)
    factor = np.ones(4, np.float32) if factor is None else np.asarray(factor, np.float32) / 255
    image = getattr(material, "baseColorTexture", None)
    if image is None:
        return lambda ids, weights: np.broadcast_to(factor, (len(ids), 4))

    pixels = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255
    pixels[..., :3] = srgb_to_linear(pixels[..., :3])
    height, width = pixels.shape[:2]
    uv = np.asarray(mesh.visual.uv, dtype=np.float32)[mesh.faces]
    border = cv2.BORDER_WRAP if np.min(uv) < 0 or np.max(uv) > 1 else cv2.BORDER_REPLICATE

    def sample(ids, weights):
        if not len(ids):
            return np.empty((0, 4), dtype=np.float32)
        coords = (uv[ids] * weights[..., None]).sum(axis=1)
        coords[:, 0] = coords[:, 0] * width - .5
        coords[:, 1] = (1 - coords[:, 1]) * height - .5
        # cv2.remap requires a destination with fewer than 32767 rows and columns.
        samples = []
        for block in np.array_split(coords, max(1, math.ceil(len(coords) / 30_000))):
            texture = cv2.remap(pixels, block[:, 0, None], block[:, 1, None], cv2.INTER_LINEAR,
                                borderMode=border)
            samples.append(texture[:, 0])
        return np.concatenate(samples) * factor

    return sample


class SourceSurface:
    def __init__(self, meshes):
        import trimesh

        vertices, faces, self.parts = [], [], []
        vertex_offset = face_offset = 0
        for mesh in meshes:
            if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
                continue
            mesh = mesh.copy()
            mesh.update_faces(mesh.nondegenerate_faces(height=1e-10))
            mesh.remove_unreferenced_vertices()
            if not len(mesh.faces):
                continue
            vertices.append(mesh.vertices)
            faces.append(mesh.faces + vertex_offset)
            if mesh.visual.kind == "texture":
                sample = texture_sampler(mesh)
            else:
                colors = np.asarray(mesh.visual.vertex_colors, dtype=np.float32) / 255
                corner_colors = colors[mesh.faces]

                def sample(ids, weights, values=corner_colors):
                    return (values[ids] * weights[..., None]).sum(axis=1)

            self.parts.append((face_offset, face_offset + len(mesh.faces), sample))
            vertex_offset += len(mesh.vertices)
            face_offset += len(mesh.faces)
        if not self.parts:
            raise ValueError("The model has no nondegenerate triangles.")
        self.vertices = np.concatenate(vertices).astype(np.float32)
        self.faces = np.concatenate(faces).astype(np.int32)
        if not np.isfinite(self.vertices).all():
            raise ValueError("The model includes nonfinite vertex positions.")
        self._scene = None

    def paint(self, ids, weights):
        rgba = np.empty((len(ids), 4), dtype=np.float32)
        for start, end, sample in self.parts:
            subset = (ids >= start) & (ids < end)
            if subset.any():
                rgba[subset] = sample(ids[subset] - start, weights[subset])
        return rgba

    def project(self, points):
        from open3d import core

        if self._scene is None:
            self._scene = ray_scene(self.vertices, self.faces)
        result = np.empty((len(points), 4), dtype=np.float32)
        for start in range(0, len(points), BATCH):
            subset = slice(start, start + BATCH)
            hits = self._scene.compute_closest_points(core.Tensor(np.ascontiguousarray(points[subset], dtype=np.float32)))
            result[subset] = self.paint(hits["primitive_ids"].numpy(), barycentric(hits["primitive_uvs"].numpy()))
        return result

    def carrier(self):
        import open3d as o3d

        if len(self.faces) <= TRIANGLE_BUDGET:
            return self.vertices, self.faces
        geometry = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(self.vertices),
                                            o3d.utility.Vector3iVector(self.faces))
        reduced = geometry.simplify_quadric_decimation(TRIANGLE_BUDGET)
        reduced.remove_degenerate_triangles().remove_unreferenced_vertices()
        return np.asarray(reduced.vertices, np.float32), np.asarray(reduced.triangles, np.int32)


def unwrap(vertices, faces):
    import xatlas

    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices, faces.astype(np.uint32))
    packing = xatlas.PackOptions()
    packing.resolution = ATLAS_SIZE
    packing.padding = ATLAS_PADDING
    atlas.generate(pack_options=packing)
    mapping, indices, uv = atlas[0]
    if not np.array_equal(mapping[indices], faces) or not np.isfinite(uv).all():
        raise RuntimeError("UV atlas does not correspond to the exported triangles.")
    return uv, indices.astype(np.int32), atlas.width, atlas.height


class DecorationOverlay:
    """Project the first visible decorative surface onto nearby structural texels."""
    def __init__(self, structural, decorative):
        self.colors = SourceSurface(decorative)
        self.structural_scene = ray_scene(structural.vertices, structural.faces)
        self.depth = float(np.linalg.norm(np.ptp(structural.vertices, axis=0)) * .01)
        self.scene = ray_scene(self.colors.vertices, self.colors.faces)
        self.painted = 0
        self.host_faces = set()
        self.projected = np.zeros(len(self.colors.parts), dtype=bool)

    def apply(self, points, normals, rgba):
        from open3d import core

        start = points + normals * self.depth
        rays = np.ascontiguousarray(np.column_stack((start, -normals)), dtype=np.float32)
        rays = core.Tensor(rays)
        host_depth = self.structural_scene.cast_rays(rays)["t_hit"].numpy()
        hits = self.scene.cast_rays(rays)
        ids = hits["primitive_ids"].numpy()
        distance = hits["t_hit"].numpy()
        selected = (distance <= self.depth * 1.001) & (distance <= host_depth + self.depth * .001)
        if selected.any():
            for index, (first, end, _) in enumerate(self.colors.parts):
                self.projected[index] |= np.any((ids[selected] >= first) & (ids[selected] < end))
            colors = self.colors.paint(ids[selected],
                                       barycentric(hits["primitive_uvs"].numpy()[selected]))
            alpha = colors[:, 3, None]
            rgba[selected, :3] = colors[:, :3] * alpha + rgba[selected, :3] * (1 - alpha)
            self.painted += int(np.count_nonzero(alpha))
            selected[selected] = alpha[:, 0] > 0
        return selected


def bake_texture(source, vertices, faces, uv, indices, width, height, overlay=None):
    import cv2
    from open3d import core

    scene = ray_scene(np.column_stack((uv, np.zeros(len(uv)))), indices)
    pixels = np.empty((height, width, 3), np.uint8)
    valid = np.zeros((height, width), dtype=bool)
    u = (np.arange(width, dtype=np.float32) + .5) / width
    v = 1 - (np.arange(height, dtype=np.float32) + .5) / height
    same_mesh = vertices is source.vertices
    if overlay is not None:
        triangles = vertices[faces]
        normals = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    rows = max(1, BATCH // width)
    for start in range(0, height, rows):
        region = slice(start, min(start + rows, height))
        x, y = np.meshgrid(u, v[region])
        rays = np.zeros((x.size, 6), dtype=np.float32)
        rays[:, 0], rays[:, 1] = x.ravel(), y.ravel()
        rays[:, 2], rays[:, 5] = 1, -1
        hit = scene.cast_rays(core.Tensor(rays))
        covered = np.isfinite(hit["t_hit"].numpy())
        ids = hit["primitive_ids"].numpy()[covered]
        weights = barycentric(hit["primitive_uvs"].numpy()[covered])
        if same_mesh:
            rgba = source.paint(ids, weights)
        else:
            points = (vertices[faces[ids]] * weights[..., None]).sum(axis=1)
            rgba = source.project(points)
        if overlay is not None and len(ids):
            points = (vertices[faces[ids]] * weights[..., None]).sum(axis=1)
            painted = overlay.apply(points, normals[ids], rgba)
            overlay.host_faces.update(np.unique(ids[painted]).tolist())
        valid[region] = covered.reshape(x.shape)
        pixels[region][valid[region]] = rgb_bytes(rgba[:, :3])
    if not valid.any():
        raise RuntimeError("The UV atlas did not cover any texels.")
    _, labels = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros((labels.max() + 1, 3), np.uint8)
    lookup[labels[valid]] = pixels[valid]
    pixels[~valid] = lookup[labels[~valid]]
    return pixels


def write_obj(path, vertices, faces, normals, uv, uv_faces):
    with path.open("w", encoding="ascii") as output:
        output.write(f"mtllib {path.name}.mtl\n")
        np.savetxt(output, vertices, fmt="v %.9g %.9g %.9g")
        np.savetxt(output, uv, fmt="vt %.9g %.9g")
        np.savetxt(output, normals, fmt="vn %.9g %.9g %.9g")
        output.write("usemtl surface\ns 1\n")
        indices = np.stack((faces, uv_faces, faces), axis=-1).reshape(-1, 9) + 1
        np.savetxt(output, indices, fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
    path.with_suffix(".obj.mtl").write_text(
        f"newmtl surface\nKa 0.2 0.2 0.2\nKd 1 1 1\nKs 0.08 0.08 0.08\nNs 24\nd 1\nillum 2\nmap_Kd {path.stem}.png\n",
        encoding="ascii",
    )


def bake_visual(source, *, reduce=True):
    from PIL import Image
    import trimesh
    from visual_roles import scene_surfaces

    surfaces = list(scene_surfaces(trimesh.load(source, force="scene", process=False)))
    surface = SourceSurface([mesh for _, mesh, decorative in surfaces if not decorative])
    prints = [mesh for _, mesh, decorative in surfaces if decorative]
    overlay = DecorationOverlay(surface, prints) if prints else None
    vertices, faces = surface.carrier() if reduce else (surface.vertices, surface.faces)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    normals = mesh.vertex_normals.astype(np.float32)
    uv, uv_faces, width, height = unwrap(vertices, faces)
    texture = Image.fromarray(bake_texture(surface, vertices, faces, uv, uv_faces, width, height, overlay))
    if overlay is not None and (len(prints) != len(overlay.projected) or not overlay.projected.all()):
        raise ValueError("A decorative surface could not be projected onto a structural surface")
    details = {"texture_only": [name for name, _, decorative in surfaces if decorative],
               "source_triangles": len(surface.faces), "decoration_texels": overlay.painted if overlay else 0}
    if not reduce and overlay:
        details["painted_faces"] = sorted(overlay.host_faces)
    return vertices, faces, normals, uv, uv_faces, texture, details


def export_rigid(source, output, *, name="mesh", meters_per_unit=None, existing_usdz=None):
    """Write a complete directory in one rename; allow reusing a curated physics asset."""
    import trimesh

    from rigid_usd import create_rigid_usdz, inspect_rigid_usdz

    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name):
        raise ValueError("The asset filename stem must be ASCII and contain no spaces or separators.")
    if meters_per_unit is not None and not (math.isfinite(meters_per_unit) and meters_per_unit > 0):
        raise ValueError("meters_per_unit must be positive and finite.")
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    vertices, faces, normals, uv, uv_faces, texture, details = bake_visual(source)
    scale = "canonical_unmeasured" if meters_per_unit is None else meters_per_unit

    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        texture.save(bundle / (name + ".png"))
        write_obj(bundle / (name + ".obj"), vertices, faces, normals, uv, uv_faces)
        usdz = bundle / (name + ".usdz")
        if existing_usdz is None:
            from compile_collision import compile_collision
            from rigid_physics_plan import rigid_plan

            plan_path = Path(temp) / "structure.json"
            plan_path.write_text(json.dumps(rigid_plan(source, meters_per_unit=meters_per_unit)))
            root = compile_collision(plan_path, Path(temp) / "collision")
            inventory = json.loads((root / "collision_plan.json").read_text())
            proxies = [trimesh.load(root / entry["path"], force="mesh", process=False)
                       for entry in inventory["parts"][0]["components"]]
            create_rigid_usdz(usdz, vertices, faces, normals, uv[uv_faces], meters_per_unit,
                              colliders=[(p.vertices, p.faces) for p in proxies])
        else:
            shutil.copyfile(existing_usdz, usdz)
            scale = "retained_usdz"
        collision_count = inspect_rigid_usdz(usdz)
        bundle.rename(output)
    return {
        "files": [str(output / (name + suffix)) for suffix in SUFFIXES],
        "vertices": len(vertices),
        "triangles": len(faces),
        **details,
        "texture_size": list(texture.size),
        "collision_shapes": collision_count,
        "scale": scale,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing colored or UV-textured GLB")
    parser.add_argument("--output", required=True, type=Path, help="New asset directory")
    parser.add_argument("--name", default="mesh", help="Shared ASCII filename stem")
    parser.add_argument("--meters-per-unit", type=float, help="USDZ scale when source model units are known")
    parser.add_argument("--existing-usdz", type=Path, help="Keep an existing one-body collider and its embedded textures")
    args = parser.parse_args()
    print(json.dumps(export_rigid(args.source, args.output, name=args.name,
                                  meters_per_unit=args.meters_per_unit, existing_usdz=args.existing_usdz), indent=2))


if __name__ == "__main__":
    main()
