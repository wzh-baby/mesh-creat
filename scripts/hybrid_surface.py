"""Texture baking utilities adapted from the existing export_rigid.py pipeline.

GLB vertex colors are linear; baked PNG and PLY colors are sRGB.
"""

import math

import numpy as np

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

        vertices, faces, vertex_colors, self.parts = [], [], [], []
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

            # TextureVisuals may not expose vertex_colors at all.  Texture
            # sampling above is authoritative; keep neutral per-vertex
            # fallbacks for dependency-light projection and export paths.
            if mesh.visual.kind == "texture":
                colors = np.ones((len(mesh.vertices), 4), dtype=np.float32)
            else:
                colors = np.asarray(mesh.visual.vertex_colors, dtype=np.float32) / 255
            if colors.shape != (len(mesh.vertices), 4):
                colors = np.tile(np.array([[0.7, 0.7, 0.7, 1.0]], dtype=np.float32), (len(mesh.vertices), 1))
            vertex_colors.append(colors)

            self.parts.append((face_offset, face_offset + len(mesh.faces), sample))
            vertex_offset += len(mesh.vertices)
            face_offset += len(mesh.faces)
        if not self.parts:
            raise ValueError("The model has no nondegenerate triangles.")
        self.vertices = np.concatenate(vertices).astype(np.float32)
        self.faces = np.concatenate(faces).astype(np.int32)
        self.vertex_colors = np.concatenate(vertex_colors).astype(np.float32)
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
        try:
            from open3d import core
        except Exception:
            # Deterministic dependency-light fallback for environments that
            # only need structure compilation. Full runs still use the
            # raycast projection above when Open3D is installed.
            from scipy.spatial import cKDTree
            indices = cKDTree(self.vertices).query(np.asarray(points, dtype=np.float32), workers=1)[1]
            return self.vertex_colors[np.asarray(indices, dtype=np.int64)]

        if self._scene is None:
            self._scene = ray_scene(self.vertices, self.faces)
        result = np.empty((len(points), 4), dtype=np.float32)
        for start in range(0, len(points), BATCH):
            subset = slice(start, start + BATCH)
            hits = self._scene.compute_closest_points(core.Tensor(np.ascontiguousarray(points[subset], dtype=np.float32)))
            result[subset] = self.paint(hits["primitive_ids"].numpy(), barycentric(hits["primitive_uvs"].numpy()))
        return result


def unwrap(vertices, faces):
    try:
        import xatlas
    except Exception:
        # A stable spherical UV fallback keeps OBJ/PNG/PLY delivery usable in
        # lightweight environments. Production SAM3D runs use xatlas.
        points = np.asarray(vertices, dtype=np.float64)
        centre = (points.min(axis=0) + points.max(axis=0)) / 2
        centred = points - centre
        radius = np.linalg.norm(centred, axis=1)
        radius[radius < 1e-9] = 1.0
        uv = np.column_stack((
            (np.arctan2(centred[:, 0], centred[:, 2]) + np.pi) / (2 * np.pi),
            (np.arcsin(np.clip(centred[:, 1] / radius, -1, 1)) + np.pi / 2) / np.pi,
        )).astype(np.float32)
        return uv, np.asarray(faces, dtype=np.int32), 1024, 1024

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


def bake_texture(source, vertices, faces, uv, indices, width, height):
    import cv2
    try:
        from open3d import core
    except Exception:
        # Rasterize one representative color per UV triangle.  This fallback
        # preserves the source appearance approximately and is only used when
        # the raycast/atlas dependencies are unavailable.
        pixels = np.zeros((height, width, 3), np.uint8)
        valid = np.zeros((height, width), dtype=np.uint8)
        if vertices is source.vertices:
            colours = rgb_bytes(source.vertex_colors[:, :3])
        else:
            colours = rgb_bytes(source.project(vertices)[:, :3])
        for triangle, uv_triangle in zip(faces, uv[indices]):
            polygon = np.rint(uv_triangle * np.array([width - 1, height - 1])).astype(np.int32)
            polygon[:, 1] = height - 1 - polygon[:, 1]
            colour = np.rint(colours[triangle].mean(axis=0)).astype(np.uint8).tolist()
            cv2.fillConvexPoly(pixels, polygon, colour)
            cv2.fillConvexPoly(valid, polygon, 1)
        valid = valid.astype(bool)
        if not valid.any():
            raise RuntimeError("The fallback UV atlas did not cover any texels.")
        _, labels = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
        lookup = np.zeros((labels.max() + 1, 3), np.uint8)
        lookup[labels[valid]] = pixels[valid]
        pixels[~valid] = lookup[labels[~valid]]
        return pixels

    scene = ray_scene(np.column_stack((uv, np.zeros(len(uv)))), indices)
    pixels = np.empty((height, width, 3), np.uint8)
    valid = np.zeros((height, width), dtype=bool)
    u = (np.arange(width, dtype=np.float32) + .5) / width
    v = 1 - (np.arange(height, dtype=np.float32) + .5) / height
    same_mesh = vertices is source.vertices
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
        valid_region = covered.reshape(x.shape)
        valid[region] = valid_region
        # ``pixels[region][mask]`` writes into a temporary advanced-indexed
        # array. Keep the row block and assign it back so baked texels are
        # actually stored in the atlas.
        row_pixels = pixels[region]
        row_pixels[valid_region] = rgb_bytes(rgba[:, :3])
        pixels[region] = row_pixels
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

def write_ply(path, vertices, faces, rgba, corner_uv):
    """Binary PLY with vertex RGBA and per-corner UVs (seams preserved)."""
    vertex = np.empty(len(vertices), dtype=[('xyz', '<f4', 3), ('rgba', 'u1', 4)])
    vertex['xyz'], vertex['rgba'] = vertices, rgba
    face = np.empty(len(faces), dtype=[('count', 'u1'), ('ids', '<i4', 3),
                                      ('uv_count', 'u1'), ('uv', '<f4', 6)])
    face['count'], face['ids'], face['uv_count'], face['uv'] = 3, faces, 6, corner_uv.reshape(-1, 6)
    header = f'''ply
format binary_little_endian 1.0
comment TextureFile mesh.png
element vertex {len(vertices)}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property uchar alpha
element face {len(faces)}
property list uchar int vertex_indices
property list uchar float texcoord
end_header
'''
    with path.open('wb') as stream:
        stream.write(header.encode('ascii'))
        stream.write(vertex.tobytes())
        stream.write(face.tobytes())
