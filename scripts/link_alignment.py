"""Verify the source-to-link transform of an exported URDF."""
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def transform_points(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def align_link(source, link, folder, scale):
    """Recover the source-to-link map and verify it against both visual point sets."""
    expected, candidates = [], [np.diag([scale, scale, scale, 1.0])]
    for item in link.findall("visual"):
        mesh = item.find("geometry/mesh")
        if mesh is None:
            continue
        path = folder / mesh.attrib["filename"]
        visual = trimesh.load(path, force="mesh", process=False)
        origin = item.find("origin")
        attrs = origin.attrib if origin is not None else {}
        matrix = np.eye(4)
        rotation = Rotation.from_euler(
            "xyz", np.fromstring(attrs.get("rpy", "0 0 0"), sep=" ")
        )
        matrix[:3, :3] = rotation.as_matrix() @ np.diag(
            np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        )
        matrix[:3, 3] = np.fromstring(attrs.get("xyz", "0 0 0"), sep=" ")
        expected.append(transform_points(visual.vertices, matrix))
        candidates.append(matrix)
        rotated = matrix.copy()
        rotated[:3, :3] = rotation.as_matrix() * scale
        candidates.append(rotated)
    if not expected:
        raise ValueError(
            f"No mesh visual available to verify frame of {link.get('name')}"
        )
    target = np.unique(np.vstack(expected), axis=0)
    tree = cKDTree(target)
    tolerance = max(2e-6, np.ptp(target, axis=0).max() * 2e-5)
    source_points = np.unique(source.vertices, axis=0)

    def matches(matrix):
        if not np.allclose(
            np.linalg.svd(matrix[:3, :3], compute_uv=False), scale, rtol=2e-5
        ):
            return False
        points = transform_points(source_points, matrix)
        return (
            tree.query(points)[0].max() <= tolerance
            and cKDTree(points).query(target)[0].max() <= tolerance
        )

    for candidate in candidates:
        if matches(candidate):
            return candidate
    # Some exporters bake origin and up-axis changes into every visual. Recover
    # the rigid map from principal axes, then verify every vertex both ways.
    from itertools import permutations, product

    local = source_points * scale
    src_axes = np.linalg.eigh(np.cov(local.T))[1]
    dst_axes = np.linalg.eigh(np.cov(target.T))[1]
    for permutation in permutations(range(3)):
        for signs in product((-1.0, 1.0), repeat=3):
            rotation = (dst_axes[:, permutation] * signs) @ src_axes.T
            if np.linalg.det(rotation) < 0:
                continue
            matrix = np.eye(4)
            matrix[:3, :3] = scale * rotation
            matrix[:3, 3] = target.mean(axis=0) - rotation @ local.mean(axis=0)
            if matches(matrix):
                return matrix
    raise ValueError(
        f"Exported visual of {link.get('name')} does not match source frame"
    )
