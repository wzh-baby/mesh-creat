import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from state_relation_compiler import StateRelationError, compile_state_tracking


class StateRelationCompilerTests(unittest.TestCase):
    def setUp(self):
        self.parts = [
            {"name": "carcass"},
            {"name": "door"},
        ]
        self.joints = [{
            "name": "door_hinge",
            "parent": "carcass",
            "child": "door",
            "type": "revolute",
        }]

    def test_component_state_is_promoted_to_part_state(self):
        result = compile_state_tracking(
            {
                "component": "door",
                "observations": [
                    {"frame_id": "closed", "state": "closed"},
                    {"frame_id": "open", "state": "open"},
                ],
            },
            self.parts,
            self.joints,
            {"closed", "open"},
        )
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["moving_parts"], ["door"])
        self.assertTrue(result["relations"][0]["motion_observed"])

    def test_declared_motion_requires_state_evidence(self):
        with self.assertRaises(StateRelationError):
            compile_state_tracking(
                {
                    "component": "door",
                    "observations": [
                        {"frame_id": "one", "state": "unknown"},
                        {"frame_id": "two", "state": "unknown"},
                    ],
                },
                self.parts,
                self.joints,
                {"one", "two"},
            )

    def test_state_frame_must_be_raw_evidence(self):
        with self.assertRaises(StateRelationError):
            compile_state_tracking(
                {
                    "component": "door",
                    "observations": [
                        {"frame_id": "not_in_rgb", "state": "closed"},
                        {"frame_id": "two", "state": "open"},
                    ],
                },
                self.parts,
                self.joints,
                {"two"},
            )


if __name__ == "__main__":
    unittest.main()
