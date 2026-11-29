"""Check calibrated view choice and preservation of openings in the exported convex pieces."""

import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from calibrated_targets import project, triangulate
from perforated_geometry import plate_colliders, solid_plate
from raw_views import choose_views


class PerforatedGeometryTests(unittest.TestCase):
    def test_visual_and_compound_both_preserve_open_and_solid_sites(self):
        outline = np.array([[-0.04, -0.03], [0.04, -0.03], [0.04, 0.03], [-0.04, 0.03]])
        holes = np.array([[-0.016, 0, 0.009], [0.016, 0, 0.005]])
        meshes = [
            solid_plate(outline, holes, 0, 0.004),
            trimesh.util.concatenate(list(plate_colliders(outline, holes, 0, 0.004))),
        ]
        for mesh in meshes:
            probes = np.array([[-0.016, 0, 0.03], [0.016, 0, 0.03], [0.003, 0, 0.03]])
            hits = mesh.ray.intersects_any(probes, np.tile([0, 0, -1], (3, 1)))
            self.assertEqual(hits.tolist(), [False, False, True])

    def test_metric_correspondence_and_complementary_view(self):
        k = np.array([[400.0, 0, 160], [0, 400.0, 120], [0, 0, 1]])
        a = {"camera": "a", "world_to_camera": np.eye(4), "intrinsics": k}
        mat = np.eye(4)
        mat[0, 3] = -0.2
        b = {**a, "camera": "b", "world_to_camera": mat}
        point = np.array([[0.1, -0.04, 1.2]])
        pixels = [project(r, point)[0][0] for r in [a, b]]
        np.testing.assert_allclose(triangulate([a, b], pixels), point[0], atol=1e-9)
        rows, held = choose_views([a, {**a, "selection_score": 1}, b], limit=2)
        self.assertEqual([r["camera"] for r in rows], ["a", "b"])
        self.assertEqual(held[0]["purpose"], "verification")
