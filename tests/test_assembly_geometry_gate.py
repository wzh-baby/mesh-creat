import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from assembly_geometry_gate import solve_scene


def box(extents, center):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center)
    return mesh


class AssemblyGeometryGateTests(unittest.TestCase):
    def scene(self):
        scene = trimesh.Scene()
        scene.add_geometry(box((1.0, 0.2, 1.0), (0, 0, 0)), node_name="body", geom_name="body")
        scene.graph.update(frame_to="door_hinge", frame_from="world", matrix=np.eye(4))
        scene.add_geometry(
            box((0.8, 0.04, 0.8), (0, -0.07, 0)),
            node_name="door_panel", geom_name="door_panel", parent_node_name="door_hinge",
        )
        scene.add_geometry(
            box((0.12, 0.04, 0.35), (0.2, -0.12, 0)),
            node_name="door_handle", geom_name="door_handle", parent_node_name="door_hinge",
        )
        return scene

    def config(self, auto_correct=True):
        return {
            "parts": [
                {"name": "body", "structure_nodes": ["body"], "rest_transform": np.eye(4).tolist()},
                {"name": "door", "structure_nodes": ["door_panel", "door_handle"], "rest_transform": np.eye(4).tolist()},
            ],
            "assembly_relations": [{
                "name": "door_front_mount",
                "kind": "front_mounted",
                "support_node": "door_panel",
                "moving_node": "door_hinge",
                "moving_part": "door",
                "container_part": "body",
                "outward_normal": [0, -1, 0],
                "clearance_m": 0.01,
                "auto_correct": auto_correct,
            }],
        }

    def test_front_mount_is_corrected_and_part_transform_follows(self):
        config = self.config()
        _, report = solve_scene(config, self.scene())
        self.assertEqual(report["status"], "passed")
        self.assertGreater(report["relations"][0]["correction_m"], 0)
        self.assertLess(config["parts"][1]["rest_transform"][1][3], 0)

    def test_ambiguous_mount_stops_when_auto_correction_disabled(self):
        with self.assertRaisesRegex(ValueError, "ASSEMBLY_SUPPORT_PENETRATION"):
            solve_scene(self.config(auto_correct=False), self.scene())


if __name__ == "__main__":
    unittest.main()
