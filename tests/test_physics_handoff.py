import json
import sys
import tempfile
import unittest
from pathlib import Path

import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_usdcraft_physics_config import build_config


class PhysicsHandoffTests(unittest.TestCase):
    def test_rigid_plan_allows_zero_hinges_and_records_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mesh = root / "body.obj"
            trimesh.creation.box().export(mesh)
            image = root / "evidence.png"
            image.write_bytes(b"image")
            plan = root / "structure_plan.json"
            plan.write_text(json.dumps({
                "mode": "structure_only",
                "physics_pending": True,
                "assembled_visual": "body.obj",
                "source_hdf5": "/data/example.hdf5",
                "parts": [{"name": "body", "visual": "body.obj"}],
                "joints": [],
            }))
            interaction = root / "interaction" / "manifest.json"
            interaction.parent.mkdir()
            interaction.write_text(json.dumps({
                "status": "interaction_ready",
                "ready_for_usdcraft": True,
            }))
            config_path = root / "usdcraft.json"
            config = build_config(
                plan,
                image=image,
                output=config_path,
                run_output=root / "run",
                interaction_manifest=interaction,
            )
            self.assertEqual(config["validation"]["min_hinges"], 0)
            self.assertEqual(config["validation"]["required_joints"], [])
            self.assertTrue(config["physics"]["evidence"])
            self.assertTrue(config_path.is_file())


if __name__ == "__main__":
    unittest.main()
