"""Independent-view fits, cavity colliders and the rotary control policy."""

from types import SimpleNamespace
import unittest

import cv2
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from validate_hinges import validate_urdf
from articulation_geometry import housing_solid
from geometry_feature_compiler import compile_features
from interior_reconstruction import reconstruct, rim_points
from interaction_contract import _promote_feature_relations
from structure_only import assign_rotary_controls


class Rig:
    size = np.array([0.5, 0.3, 0.35])
    translation = np.zeros(3)
    rotation = np.eye(3)

    def __init__(self):
        k = np.array([[900.0, 0, 400], [0, 900.0, 300], [0, 0, 1]])
        rv = np.array([0.0, 0.0, 0.0])
        self.views = SimpleNamespace(
            cameras={
                c: (k, np.zeros(5), rv, np.array([dx, -0.23, 1.0]))
                for c, dx in zip("abc", [-0.18, 0.08, -0.43])
            }
        )

    def project(self, camera, p):
        k, d, rv, t = self.views.cameras[camera]
        return cv2.projectPoints(np.ascontiguousarray(p, dtype=float), rv, t, k, d)[
            0
        ].reshape(-1, 2)


class InteriorTests(unittest.TestCase):
    def setUp(self):
        self.h = Rig()
        self.opening = np.array(
            [
                [0.05, 0.04, 0.31],
                [0.41, 0.04, 0.31],
                [0.41, 0.26, 0.31],
                [0.05, 0.26, 0.31],
            ]
        )
        self.rows = []
        for cam in "abc":
            project = lambda p: self.h.project(cam, p).tolist()
            self.rows.append(
                dict(
                    camera=cam,
                    ref=1,
                    role="check" if cam == "c" else "fit",
                    opening=dict(zip(("bl", "br", "tr", "tl"), project(self.opening))),
                    floor_seams={"left": project([[0.05, 0.04, 0.13]])[0]},
                    rim=project(rim_points([0.24, 0.16, 0.05, 0.11], 1, 20)),
                )
            )
        self.spec = dict(
            id="test",
            profile="rectangular",
            views=self.rows,
            attachment=dict(id="plate", shape="horizontal_disc"),
        )

    def test_rim_and_partial_back(self):
        self.rows[0]["back"] = {"bl": [323, 250]}
        built, detail, report = reconstruct(self.h, self.spec, [1])
        self.assertEqual(detail["id"], "plate")
        self.assertEqual(report["surfaces"]["back"]["status"], "inferred")
        self.assertAlmostEqual(report["surfaces"]["disc"]["radius_m"], 0.11)
        self.assertLess(report["surfaces"]["disc"]["heldout_px"], 0.01)
        self.assertLess(report["surfaces"]["left_floor_edge"]["heldout_px"], 0.01)
        np.testing.assert_allclose(report["opening_asset_m"], self.opening, atol=1e-6)
        self.assertGreater(built["bounds"][1][2], 1)

    def test_rejected_validation_camera(self):
        self.rows[-1]["opening"]["br"][0] += 40
        with self.assertRaisesRegex(ValueError, "reprojection"):
            reconstruct(self.h, self.spec, [1])
        self.rows[-1]["camera"] = "a"
        with self.assertRaisesRegex(ValueError, "separate validation camera"):
            reconstruct(self.h, self.spec, [1])

    def test_concave_polygon_collision_keeps_opening(self):
        polygon = np.array(
            [[0.1, 0.1], [0.85, 0.1], [0.85, 0.4], [0.4, 0.4], [0.4, 0.85], [0.1, 0.85]]
        )
        front = np.column_stack((polygon, np.full(6, 1.01)))
        back = front.copy()
        back[:, 2] = np.linspace(0.1, 0.16, 6)
        pieces = []
        mesh = housing_solid(
            np.ones(3), [], [dict(front=front, back=back, polygon=polygon)], pieces
        )
        self.assertTrue(mesh.is_watertight)
        self.assertAlmostEqual(sum(p.volume for p in pieces), mesh.volume, places=5)
        for p in pieces:
            self.assertTrue(p.is_convex)
        for point, inside in [
            ([0.2, 0.2, 0.55], False),
            ([0.71, 0.69, 0.55], True),
            ([0.21, 0.19, 0.03], True),
        ]:
            self.assertEqual(any(p.contains([point])[0] for p in pieces), inside)
        bounds = {"bounds": [[0.1, 0.1, 0.1], [0.9, 0.9, 1.1]]}
        self.assertEqual(
            reconstruct(self.h, bounds, [1])[2]["source"], "inferred_legacy_bounds"
        )

    def test_rotary_fragment_is_separate_and_unlimited(self):
        feature = dict(
            id="control",
            kind="knob",
            part="panel",
            confidence=0.9,
            evidence=["picture"],
            radius_m=0.02,
            height_m=0.01,
            limits=[0, 0.3],
        )
        config = dict(
            root="panel", parts=[dict(name="panel", rest_transform=np.eye(4).tolist())]
        )
        compilation = compile_features([feature], ["panel"])
        assign_rotary_controls(config, compilation, {})
        self.assertEqual(len(compilation.meshes["control"]), 1)
        self.assertEqual(compilation.meshes["panel"], [])
        joints = _promote_feature_relations(
            {**config, "features": compilation.features}, []
        )
        self.assertTrue(joints[0]["continuous"])
        self.assertNotIn("limits", joints[0])
        self.assertTrue(compilation.relations[0]["continuous"])

    def test_continuous_urdf_and_fixed_accessory(self):
        template = """<robot name="cabinet"><link name="case"/><link name="dial">
          <inertial><mass value=".2"/></inertial>
          <visual><geometry><sphere radius=".01"/></geometry></visual>
          <collision><geometry><sphere radius=".01"/></geometry></collision></link>
          <link name="tray"/><joint name="dial_joint" type="continuous">
          <parent link="case"/><child link="dial"/><axis xyz="0 0 1"/>{}</joint>
          <joint name="tray_joint" type="fixed"><parent link="case"/><child link="tray"/></joint></robot>"""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.urdf"
            path.write_text(template.format(""))
            report = validate_urdf(path, required_joints=["dial_joint", "tray_joint"])
            self.assertTrue(report["ok"], report)
            self.assertIsNone(report["hinges"][0]["limits_rad"])
            path.write_text(
                template.format(
                    '<limit effort="1" velocity="3" lower="0" upper="6.28"/>'
                )
            )
            self.assertFalse(validate_urdf(path)["ok"])
