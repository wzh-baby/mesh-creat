import sys
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from structure_only import _face_ownership_report, _validate_structure_config, build
from build_hybrid_asset import partition


class WholeFirstStructureTests(unittest.TestCase):
    def test_articulated_config_defaults_to_one_whole_mesh(self):
        config = {
            "schema_version": 1,
            "base_mode": "fixed",
            "root": "carcass",
            "multiview": {"config": "views.json", "anchor": "front", "seed": 42},
            "parts": [
                {
                    "name": "carcass",
                    "rest_transform": np.eye(4).tolist(),
                    "evidence": ["fixed frame"],
                },
                {
                    "name": "door",
                    "rest_transform": np.eye(4).tolist(),
                    "evidence": ["open frame"],
                },
            ],
            "joints": [{
                "name": "door_hinge",
                "parent": "carcass",
                "child": "door",
                "type": "revolute",
                "axis": [0, 0, 1],
                "limits": [0, 1.5],
            }],
        }
        _validate_structure_config(config)

    def test_face_ownership_is_fail_closed(self):
        mesh = trimesh.creation.box()
        report = _face_ownership_report(mesh, np.zeros(len(mesh.faces), dtype=np.int64), [{"name": "body"}])
        self.assertEqual(report["coverage_ratio"], 1.0)
        self.assertEqual(report["status"], "passed")

        failed = _face_ownership_report(
            mesh,
            np.r_[np.zeros(len(mesh.faces) - 1, dtype=np.int64), -np.ones(1, dtype=np.int64)],
            [{"name": "body"}],
        )
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["unassigned_faces"], 1)

    def test_axis_threshold_can_partition_a_whole_surface(self):
        mesh = trimesh.creation.box(extents=[1.0, 2.0, 1.0])
        parts = [
            {"name": "body", "ownership_rule": {"kind": "axis_threshold", "axis": [0, 1, 0], "threshold": 0.0, "side": "below"}},
            {"name": "pump", "ownership_rule": {"kind": "axis_threshold", "axis": [0, 1, 0], "threshold": 0.0, "side": "above"}},
        ]
        labels = partition(mesh, parts, None)
        self.assertEqual(len(labels), len(mesh.faces))
        self.assertEqual(set(labels.tolist()), {0, 1})

    def test_whole_source_and_part_textures_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trimesh.creation.box(extents=[1.0, 2.0, 1.0]).export(root / "whole.obj")
            identity = np.eye(4).tolist()
            config = {
                "schema_version": 1,
                "appearance_pipeline": "legacy_mesh",
                "visual_mode": "whole",
                "source_mesh": "whole.obj",
                "source_to_asset": identity,
                "base_mode": "fixed",
                "root": "body",
                "parts": [
                    {"name": "body", "rest_transform": identity, "evidence": ["body"], "ownership_rule": {"kind": "axis_threshold", "axis": [0, 1, 0], "threshold": 0, "side": "below"}},
                    {"name": "top", "rest_transform": identity, "evidence": ["top"], "ownership_rule": {"kind": "axis_threshold", "axis": [0, 1, 0], "threshold": 0, "side": "above"}},
                ],
                "joints": [{"name": "fixed_top", "type": "fixed", "parent": "body", "child": "top"}],
            }
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            output = root / "output"
            build(config_path, output)
            self.assertTrue((output / "whole_source.glb").is_file())
            self.assertEqual(json.loads((output / "face_ownership_report.json").read_text())["status"], "passed")
            self.assertEqual(json.loads((output / "texture_manifest.json").read_text())["status"], "passed")


if __name__ == "__main__":
    unittest.main()
