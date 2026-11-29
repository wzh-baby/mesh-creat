import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from caster_assembly import expand_casters


class CasterAssemblyTests(unittest.TestCase):
    def plan(self):
        return dict(
            parts=[{"name": key} for key in ("chassis", "bracket", "tire")],
            features=[
                dict(
                    kind="caster_assembly",
                    id="rear",
                    base="chassis",
                    fork="bracket",
                    wheel="tire",
                    swivel_axis=[0, 0, 1],
                    rolling_axis=[1, 0, 0],
                    pivot=[0, 0, 0.08],
                    center=[0, 0.03, 0.025],
                )
            ],
        )

    def test_nested_unlimited_bearings_and_repeat_compilation(self):
        model = expand_casters(self.plan())
        self.assertEqual(
            [(j["parent"], j["child"]) for j in model["joints"]],
            [("chassis", "bracket"), ("bracket", "tire")],
        )
        self.assertTrue(
            all(j["continuous"] and "limits" not in j for j in model["joints"])
        )
        self.assertEqual(expand_casters(model), model)

    def test_invalid_trail_and_duplicate_child(self):
        model = self.plan()
        model["features"][0]["center"] = [0.02, 0, 0.025]
        with self.assertRaisesRegex(ValueError, "displacement"):
            expand_casters(model)
        model = self.plan()
        model["joints"] = [dict(name="other", child="tire")]
        with self.assertRaisesRegex(ValueError, "Conflicting joint"):
            expand_casters(model)
