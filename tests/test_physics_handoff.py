import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from compile_interaction import compile_interaction
from make_usdcraft_physics_config import build_config
from rigid_physics_plan import rigid_plan
from run_usdcraft import build_plan
import run_asset_pipeline


class PhysicsHandoffTests(unittest.TestCase):
    def test_standalone_usdcraft_defaults_to_codex_and_rejects_provider(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "config.json"
            settings = {"source_mesh": "mesh.glb", "image": "photo.jpg", "output": "outputs/new",
                        "validation": {"allow_unobserved_structure": True}}
            config.write_text(json.dumps(settings))
            with patch.dict(os.environ, {"USDCRAFT_OUTPUT_ROOT": str(root / "outputs")}):
                plan = build_plan(config, workspace=root)
            self.assertEqual(plan["backend"], "codex")
            self.assertIn("reconstruction-codex", plan["command"])
            config.write_text(json.dumps({**settings, "backend": "provider"}))
            with self.assertRaisesRegex(ValueError, "Set backend to 'codex'"):
                build_plan(config, workspace=root)

    def test_legacy_provider_recipe_rejected_before_reconstruction(self):
        with tempfile.TemporaryDirectory() as temporary:
            recipe = Path(temporary) / "recipe.json"
            recipe.write_text(json.dumps({"physics": {"backend": "provider"}}))
            with patch.object(sys, "argv", ["asset-pipeline", str(recipe)]):
                with self.assertRaisesRegex(ValueError, "Set backend to 'codex'"):
                    run_asset_pipeline.main()
            self.assertEqual(list(recipe.parent.iterdir()), [recipe])

    def test_no_physics_prompt_routes_to_collision_delivery(self):
        from run_asset_pipeline import requests_collision_only
        self.assertTrue(requests_collision_only("请还原杯子，本次不需要物理属性。"))
        self.assertTrue(requests_collision_only("skip physics estimation"))
        self.assertFalse(requests_collision_only("需要物理属性"))
        self.assertFalse(requests_collision_only("不是不需要物理属性"))
        for suffix in ("zip", "h5", "hdf5", "mp4"):
            with self.subTest(suffix=suffix), patch.object(
                sys, "argv", ["asset-pipeline", f"recording.{suffix}", "--prompt", "不需要物理属性"]
            ), patch.object(run_asset_pipeline, "_run") as run:
                run_asset_pipeline.main()
                self.assertIn("--collision-only", run.call_args.args[0])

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
            with patch.dict(os.environ, {"USDCRAFT_CODEX_MODEL": "worker-model", "USDCRAFT_CODEX_REASONING": "medium"}):
                config = build_config(
                    plan,
                    image=image,
                    output=config_path,
                    run_output=root / "run",
                    interaction_manifest=interaction,
                )
            self.assertEqual(config["backend"], "codex")
            self.assertEqual(config["options"]["model"], "worker-model")
            self.assertEqual(config["options"]["reasoning"], "medium")
            self.assertEqual(config["validation"]["min_hinges"], 0)
            self.assertEqual(config["validation"]["required_joints"], [])
            self.assertTrue(config["physics"]["evidence"])
            self.assertTrue(config_path.is_file())


    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo runtime unavailable")
    def test_existing_mesh_passes_zero_joint_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mesh = root / "body.glb"
            trimesh.creation.box(extents=[1, 2, 3]).export(mesh)
            plan = root / "rigid-plan.json"
            plan.write_text(json.dumps(rigid_plan(mesh, meters_per_unit=0.1)))
            interaction, passed = compile_interaction(
                plan, root / "interaction", mujoco_python=sys.executable, steps=4
            )
            self.assertTrue(passed, (interaction / "interaction_validation.json").read_text())
            import mujoco

            model = mujoco.MjModel.from_xml_path(str(interaction / "interaction_validation.xml"))
            self.assertEqual(model.njnt, 0)
            self.assertEqual(model.ngeom, 1)
            self.assertAlmostEqual(model.mesh_scale[0, 0], 0.1)
            image = root / "evidence.png"
            image.touch()
            config = build_config(plan, image=image, output=root / "config.json",
                                  run_output=root / "physics", interaction_manifest=interaction / "manifest.json")
            self.assertEqual(config["source_mesh"], str(mesh))
            self.assertEqual(config["frame"], {"up_axis": "+Y", "meters_per_unit": 0.1})
            self.assertEqual(config["validation"], {"min_hinges": 0, "required_joints": []})

    def test_rigid_asset_recipe_plans_physics_without_structure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "episode.hdf5").touch()
            (root / "mesh.json").write_text(json.dumps({"meters_per_unit": 0.2}))
            recipe = root / "recipe.json"
            recipe.write_text(json.dumps({
                "output": "out", "source_hdf5": "episode.hdf5",
                "sam2": {"prompts": "prompts.json"}, "sam3d": {"config": "mesh.json"},
                "physics": {"rigid": True},
            }))
            with patch.object(sys, "argv", ["asset-pipeline", str(recipe), "--plan"]):
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    run_asset_pipeline.main()
            stages = json.loads(stdout.getvalue())["stages"]
            self.assertNotIn("structure", stages)
            self.assertEqual(stages["appearance"][2], "${SAM3D_MESH}")
            self.assertEqual(Path(stages["physics"][2]), root / "out/appearance/mesh.glb")
            reference = stages["physics"].index("--collision-reference")
            self.assertEqual(stages["physics"][reference + 1], "${SAM3D_MESH}")
            self.assertEqual(stages["physics"][-3:], ["--rigid", "--meters-per-unit", "0.2"])
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
