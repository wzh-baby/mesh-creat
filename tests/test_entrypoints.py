"""Regression coverage for multiview routing and planning."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import run_sam3d_multiview
from multiview_inputs import load_views

import pipeline


class EntrypointTests(unittest.TestCase):
    def test_interaction_and_mujoco_routes_are_registered(self):
        self.assertEqual(pipeline.STAGES["interaction"], ("compile_interaction.py", "physics"))
        self.assertEqual(pipeline.STAGES["validate-mujoco"], ("validate_mujoco_interaction.py", "physics"))
        self.assertEqual(pipeline.STAGES["physics"], ("run_physics_pipeline.py", "host"))

    def test_physics_route_uses_configured_physics_python(self):
        with patch.object(
            sys,
            "argv",
            ["pipeline.py", "--python-physics", "/tmp/mujoco-python", "physics", "plan.json", "--image", "image.png", "--output", "out"],
        ), patch("pipeline.subprocess.call", return_value=0) as run:
            self.assertEqual(pipeline.main(), 0)
            self.assertIn("--mujoco-python", run.call_args.args[0])
            self.assertIn("/tmp/mujoco-python", run.call_args.args[0])

    def test_interaction_uses_configured_physics_python(self):
        with patch.object(
            sys,
            "argv",
            ["pipeline.py", "--python-physics", "/tmp/mujoco-python", "interaction", "plan.json", "--output", "out"],
        ), patch("pipeline.subprocess.call", return_value=0) as run:
            self.assertEqual(pipeline.main(), 0)
            self.assertIn("--mujoco-python", run.call_args.args[0])
            self.assertIn("/tmp/mujoco-python", run.call_args.args[0])

    def test_reconstruction_route_and_compatibility_alias(self):
        routes = {
            "reconstruct": "run_sam3d_multiview.py",
            "multiview": "run_sam3d_multiview.py",
        }
        for stage, script in routes.items():
            with (
                self.subTest(stage=stage),
                patch.object(
                    sys,
                    "argv",
                    ["pipeline.py", "--gpu", "1", stage, "recipe.json", "--plan"],
                ),
                patch("pipeline.subprocess.call", return_value=0) as run,
            ):
                self.assertEqual(pipeline.main(), 0)
                command = run.call_args.args[0]
                self.assertEqual(Path(command[1]).name, script)
                self.assertEqual(command[2:], ["recipe.json", "--plan"])
                self.assertEqual(
                    run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "1"
                )
                self.assertTrue(Path(command[1]).is_file())

    def test_runtime_fallback_does_not_point_to_missing_venv(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pipeline, "ROOT", Path(tmp)),
            patch.dict(os.environ, {}, clear=True),
        ):
            self.assertEqual(pipeline.default_python("mesh"), Path(sys.executable))
            with patch.dict(os.environ, {"MESH_PYTHON": "/custom/python"}):
                self.assertEqual(
                    pipeline.default_python("mesh"), Path("/custom/python")
                )
            self.assertEqual(pipeline.default_physics_python(), Path(sys.executable))

    def test_old_config_has_actionable_migration_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.json"
            path.write_text(
                json.dumps({"episode": "episode", "prompts": "prompts.json"})
            )
            with self.assertRaisesRegex(ValueError, r"multiview\.example\.json"):
                load_views(path)

    def test_multiview_plan_and_reconstruction_outputs(self):
        import numpy as np
        import torch
        import trimesh
        from omegaconf import OmegaConf
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rgb = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(root / "rgb.png")
            mask = np.zeros((32, 32), np.uint8)
            mask[4:28, 4:28] = 255
            Image.fromarray(mask).save(root / "mask.png")
            config = root / "recipe.json"
            config.write_text(
                json.dumps(
                    {
                        "object": "test",
                        "output": "unused",
                        "same_object_state": True,
                        "anchor": "a",
                        "anchor_weight": 2,
                        "meters_per_unit": 0.04,
                        "views": [
                            {"id": name, "rgb": "rgb.png", "mask": "mask.png"}
                            for name in ["a", "b"]
                        ],
                    }
                )
            )
            output = root / "existing"
            output.mkdir()
            sentinel = output / "manifest.json"
            sentinel.write_text("keep")
            argv = [
                "run",
                str(config),
                "--output",
                str(output),
                "--fusion-stages",
                "slat",
            ]
            with (
                patch.object(sys, "argv", argv + ["--plan"]),
                patch("sys.stdout", new_callable=io.StringIO) as stdout,
            ):
                run_sam3d_multiview.main()
                plan = json.loads(stdout.getvalue())
                self.assertEqual(plan["fusion_stages"], ["slat"])
                self.assertEqual(plan["views"][0]["weight"], 2)
                self.assertEqual(plan["output"], str(output))
                self.assertEqual(plan["meters_per_unit"], 0.04)
                self.assertNotIn("rigid_export", plan)
            with (
                patch.object(sys, "argv", argv),
                patch("run_sam3d_multiview.load_pipeline") as loader,
            ):
                with self.assertRaises(FileExistsError):
                    run_sam3d_multiview.main()
                loader.assert_not_called()
            self.assertEqual(sentinel.read_text(), "keep")

            destination = root / "generated"
            engine = SimpleNamespace(
                compute_pointmap=lambda _: {"pointmap": None},
                preprocess_image=lambda *args, **kwargs: {},
                ss_preprocessor=None,
                slat_preprocessor=None,
                run=lambda *args, **kwargs: {
                    "glb": trimesh.creation.box(),
                    "translation": torch.zeros(3),
                },
            )
            with (
                patch.object(
                    sys, "argv", ["run", str(config), "--output", str(destination)]
                ),
                patch(
                    "run_sam3d_multiview.load_pipeline",
                    return_value=(engine, OmegaConf.create({})),
                ),
                patch("multiview_fusion.generation_fusion", return_value=nullcontext()),
                patch("torch.cuda.reset_peak_memory_stats"),
                patch("torch.cuda.max_memory_allocated", return_value=0),
                patch("torch.cuda.empty_cache"),
                patch("sys.stdout", new_callable=io.StringIO),
            ):
                run_sam3d_multiview.main()
            manifest = json.loads((destination / "manifest.json").read_text())
            candidate = Path(manifest["runs"][0]["directory"])
            self.assertEqual(
                {path.name for path in candidate.iterdir()},
                {
                    "mesh.glb",
                    "prediction_arrays.npz",
                    "run.json",
                    "pipeline_resolved.yaml",
                    "fusion_trace.json",
                },
            )
            with np.load(candidate / "prediction_arrays.npz") as arrays:
                np.testing.assert_array_equal(arrays["translation"], np.zeros(3))


if __name__ == "__main__":
    unittest.main()
