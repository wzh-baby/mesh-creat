import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fidelity_review import NeedsReview, evidence_check, finish


class FidelityEvidenceTests(unittest.TestCase):
    def test_good_anchor_iou_cannot_replace_a_held_out_view(self):
        checks = evidence_check(
            {
                "anchor_silhouette_iou": 0.99,
                "appearance": {"photo_area_fraction": 0.9},
            }
        )
        self.assertFalse(checks[0]["passed"])

    def test_registered_profile_checks_holdouts_and_real_photo_fraction(self):
        fit = {
            "geometry_verification": [
                {"role": "anchor", "silhouette_iou": 0.96},
                {"role": "check", "silhouette_iou": 0.89},
            ],
            "appearance": {"photo_area_fraction": 0.34},
        }
        self.assertTrue(all(check["passed"] for check in evidence_check(fit)))
        fit["appearance"]["photo_area_fraction"] = 0.10
        self.assertFalse(evidence_check(fit)[1]["passed"])

    def test_agent_pass_cannot_override_numeric_rejection(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fidelity.json"
            with self.assertRaises(NeedsReview):
                finish(path, {"checks": []}, {"verdict": "pass"}, blocked=True)
            self.assertEqual(json.loads(path.read_text())["status"], "needs_review")
