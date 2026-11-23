import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from structure_operator_dispatch import select_operators


class StructureOperatorDispatchTests(unittest.TestCase):
    def test_relations_select_deduplicated_operator_set(self):
        plan = {
            "joints": [
                {"type": "screw"},
                {"type": "thread"},
                {"type": "revolute"},
                {"type": "prismatic"},
            ],
            "features": [{"kind": "button"}, {"kind": "handle"}],
        }
        self.assertEqual(select_operators(plan), ["hinge", "slider", "thread"])

    def test_screw_feature_selects_thread_without_joint(self):
        self.assertEqual(
            select_operators({"features": [{"kind": "screw"}]}), ["thread"]
        )


if __name__ == "__main__":
    unittest.main()
