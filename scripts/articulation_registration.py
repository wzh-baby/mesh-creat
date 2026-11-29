"""Register the SAM3D closed surface to the calibrated rest frame using RGB evidence."""

import itertools

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh


def register(path, housing, frames, rest, out):
    mesh = trimesh.load(path, force="mesh", process=False)
    material = mesh.visual.material
    image = getattr(material, "baseColorTexture", None)
    if image is None:
        image = material.image
    src = np.asarray(image.convert("RGB"))
    local = np.linalg.inv(mesh.bounding_box_oriented.primitive.transform)
    points = trimesh.transform_points(mesh.vertices, local)
    uv = np.asarray(mesh.visual.uv)

    def colors(coords):
        u, v = (coords % 1).T
        return src[
            ((1 - v) * (src.shape[0] - 1)).astype(int),
            (u * (src.shape[1] - 1)).astype(int),
        ]

    indices = np.random.default_rng(42).choice(
        len(points), min(6000, len(points)), replace=False
    )
    rgb = colors(uv[indices])
    refs = {
        c: cv2.cvtColor(cv2.imread(r["rgb"]), cv2.COLOR_BGR2RGB)
        for (c, t), r in frames.items()
        if t == rest
    }
    scores = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            axes = np.eye(3)[list(perm)] * np.array(signs)[:, None]
            if np.linalg.det(axes) < 0:
                continue
            rotated = points @ axes.T
            lo, hi = np.percentile(rotated, [0.2, 99.8], axis=0)
            extent = hi - lo
            scale = np.median(housing.size / extent)
            offset = (housing.size - (lo + hi) * scale) / 2
            aligned = rotated[indices] * scale + offset
            errors = []
            for c, im in refs.items():
                _, _, rv, t = housing.views.cameras[c]
                camera = (
                    -cv2.Rodrigues(rv)[0].T @ t - housing.translation
                ) @ housing.rotation
                normals = mesh.vertex_normals[indices] @ local[:3, :3].T @ axes.T
                uv_img = housing.project(c, aligned).round().astype(int)
                good = (
                    (np.sum(normals * (camera - aligned), axis=1) > 0)
                    & (uv_img >= 0).all(1)
                    & (uv_img < im.shape[1::-1]).all(1)
                )
                x, y = uv_img[good].T
                if good.any():
                    errors.append(np.mean(abs(rgb[good].astype(float) - im[y, x])))
            if not errors:
                continue
            score = float(
                np.mean(errors) / 255
                + np.mean(abs(np.log(scale * extent / housing.size)))
            )
            transform = np.eye(4)
            transform[:3, :3] = axes * scale
            transform[:3, 3] = offset
            scores.append((score, transform @ local))
    score, tr = min(scores, key=lambda x: x[0])
    mesh.apply_transform(tr)
    mesh.export(out / "whole_registered.glb")
    # A spatial lookup supplies inferred colour only on unseen exterior faces.
    tree = cKDTree(mesh.vertices)
    return (
        tree,
        colors(uv),
        dict(
            matrix=tr.tolist(),
            cost=score,
            mode="oriented-bounds similarity ranked by multiview RGB and metric extents",
        ),
    )
