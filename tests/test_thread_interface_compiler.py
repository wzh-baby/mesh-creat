import unittest
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from thread_interface_compiler import _cylinder_axis, _feature_pair, _validate_interface


class ThreadInterfaceCompilerTests(unittest.TestCase):
    def setUp(self):
        self.parts = {"body": {}, "cap": {}}
        self.meshes = {
            "body": _cylinder_axis(0.012, 0.08, [0, 0.04, 0], np.array([0, 1, 0])),
            "cap": _cylinder_axis(0.014, 0.02, [0, 0.075, 0], np.array([0, 1, 0])),
        }

    def test_pair_passes_and_generates_two_features(self):
        item = {
            "name": "cap_thread", "parent": "body", "child": "cap",
            "axis": [0, 1, 0], "origin": [0, 0.07, 0],
            "pitch_m": 0.0025, "turns": 3.0, "ridge_height_m": 0.0003,
            "clearance_m": 0.0002, "male_radius_m": 0.0105,
            "female_radius_m": 0.013, "engagement_height_m": 0.0075,
        }
        result = _validate_interface(item, self.meshes, self.parts)
        self.assertEqual(result["status"], "passed")
        self.assertEqual([f["mode"] for f in _feature_pair(result)], ["male", "female"])

    def test_diameter_mismatch_fails_closed(self):
        item = {
            "name": "cap_thread", "parent": "body", "child": "cap",
            "axis": [0, 1, 0], "origin": [0, 0.07, 0],
            "pitch_m": 0.0025, "turns": 3.0, "ridge_height_m": 0.0003,
            "clearance_m": 0.0002, "male_radius_m": 0.013,
            "female_radius_m": 0.013, "engagement_height_m": 0.0075,
        }
        with self.assertRaisesRegex(ValueError, "exceeds female"):
            _validate_interface(item, self.meshes, self.parts)

    def test_cap_derived_adapter_fills_missing_neck_geometry(self):
        item = {
            "name": "cap_thread", "parent": "body", "child": "cap",
            "axis": [0, 1, 0], "origin": [0, 0.07, 0],
            "pitch_m": 0.0025, "turns": 3.0,
            "geometry_adapter": "cap_derived_neck",
            "cap_wall_ratio": 0.33, "thread_root_margin_m": 0.001,
            "clearance_m": 0.0002, "engagement_height_m": 0.0075,
        }
        result = _validate_interface(item, self.meshes, self.parts)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["geometry_adapter"], "cap_derived_neck")
        self.assertGreater(result["female_radius_m"], result["male_radius_m"])
        self.assertIn("cap_barrel_radius_m", result["geometry_adapter_evidence"])


if __name__ == "__main__":
    unittest.main()
