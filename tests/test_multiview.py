"""Regression tests for fusion safety and camera-dependent latent isolation."""

import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from multiview_fusion import (
    FusionOptions,
    VelocityFusion,
    fuse_velocities,
    generation_fusion,
)
from multiview_inputs import load_views


class FusionTests(unittest.TestCase):
    def test_disabled_helper_cannot_change_shape(self):
        anchor = torch.tensor([1.0, -2.0])
        other = torch.tensor([-100.0, 999.0])
        out, _ = fuse_velocities([anchor, other], [1.0, 0.0], "consensus", 1.0)
        self.assertTrue(torch.equal(out, anchor))

    def test_conflicting_vote_does_not_cancel_structure(self):
        a = torch.tensor([2.0, -3.0])
        b = torch.tensor([-100.0, 100.0])
        out, stats = fuse_velocities([a, b], [1.0, 1.0], "consensus", 1.0)
        self.assertTrue(torch.equal(out, a))  # tied vote uses anchor
        self.assertGreater(stats["conflict_fraction"], 0)
        mean, _ = fuse_velocities([a, b], [1.0, 1.0], "mean", 1.0)
        self.assertFalse(torch.equal(mean, a))

    def test_reliable_helpers_can_override_anchor_hypothesis(self):
        out, _ = fuse_velocities(
            [torch.tensor([2.0]), torch.tensor([-3.0]), torch.tensor([-5.0])],
            [1.0, 1.0, 1.0],
            "consensus",
            1.0,
        )
        self.assertEqual(out.item(), -4.0)

    def test_invalid_weights_and_settings_rejected(self):
        for weights in ([0.0, 1.0], [1.0, -1.0], [1.0, float("nan")]):
            with self.assertRaises(ValueError):
                fuse_velocities([torch.ones(1)] * 2, weights, "consensus", 1.0)
        with self.assertRaises(ValueError):
            FusionOptions(early_fraction=1.5)

    def test_helper_pose_is_independent_and_stops_at_cutoff(self):
        calls = []

        def forward(x, t, view, **kwargs):
            calls.append((view, float(x["pose"].item()), float(x["shape"].item())))
            return {
                "shape": torch.tensor([2.0 + view]),
                "pose": torch.tensor([10.0 + 10 * view]),
            }

        adapter = VelocityFusion(
            forward,
            [((1,), {})],
            [1.0, 1.0],
            FusionOptions(early_fraction=0.5),
            4,
            1000.0,
        )
        result = adapter(
            {"shape": torch.zeros(1), "pose": torch.zeros(1)}, torch.tensor([0.0]), 0
        )
        self.assertEqual(result["pose"].item(), 10.0)
        adapter(
            {"shape": torch.tensor([7.0]), "pose": torch.tensor([1.0])},
            torch.tensor([100.0]),
            0,
        )
        # Helper has integrated its own velocity (20 * .1), not anchor's pose.
        self.assertEqual(calls[-1], (1, 2.0, 7.0))
        adapter(
            {"shape": torch.zeros(1), "pose": torch.zeros(1)}, torch.tensor([200.0]), 0
        )
        self.assertEqual(len(calls), 5)
        self.assertFalse(adapter.records[-1]["helper_fusion"])

    def test_single_mode_is_exact_anchor_forward(self):
        value = torch.randn(1, 10, 8)
        adapter = VelocityFusion(
            lambda *a, **k: value,
            [((None,), {})],
            [1.0, 1.0],
            FusionOptions(mode="single"),
            5,
            1000.0,
        )
        self.assertIs(adapter(value, torch.tensor([0.0])), value)

    def test_inference_error_restores_original_methods(self):
        original_forward = lambda *args, **kwargs: torch.zeros(1)
        model = SimpleNamespace(forward=original_forward)
        generator = SimpleNamespace(
            reverse_fn=model,
            _solver_method="euler",
            inference_steps=5,
            time_scale=1000.0,
        )

        def fail(*args, **kwargs):
            raise RuntimeError("decoder failed")

        pipeline = SimpleNamespace(
            sample_sparse_structure=fail,
            sample_slat=fail,
            models={"ss_generator": generator, "slat_generator": generator},
            shape_model_dtype=torch.float32,
            dtype=torch.float32,
        )
        with (
            patch("torch.autocast", return_value=nullcontext()),
            self.assertRaisesRegex(RuntimeError, "decoder failed"),
            generation_fusion(pipeline, [], [1.0], FusionOptions(), {}),
        ):
            pipeline.sample_sparse_structure({})
        self.assertIs(pipeline.sample_sparse_structure, fail)
        self.assertIs(pipeline.sample_slat, fail)
        self.assertIs(model.forward, original_forward)

    def test_stage_ablation_leaves_disabled_method_untouched(self):
        original_ss = lambda *a, **k: None
        original_slat = lambda *a, **k: None
        pipeline = SimpleNamespace(
            sample_sparse_structure=original_ss, sample_slat=original_slat
        )
        with generation_fusion(
            pipeline, [], [1.0], FusionOptions(), {}, stages=("ss",)
        ):
            self.assertIsNot(pipeline.sample_sparse_structure, original_ss)
            self.assertIs(pipeline.sample_slat, original_slat)
        self.assertIs(pipeline.sample_sparse_structure, original_ss)
        self.assertIs(pipeline.sample_slat, original_slat)
        with generation_fusion(pipeline, [], [1.0], FusionOptions(), {}, stages=()):
            self.assertIs(pipeline.sample_sparse_structure, original_ss)
            self.assertIs(pipeline.sample_slat, original_slat)
        with self.assertRaises(ValueError):
            with generation_fusion(
                pipeline, [], [1.0], FusionOptions(), {}, stages=("bad",)
            ):
                pass


class InputTests(unittest.TestCase):
    def test_bad_sync_and_calibration_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.fromarray(np.full((30, 30, 3), 128, np.uint8)).save(root / "rgb.png")
            m = np.zeros((30, 30), np.uint8)
            m[5:25, 5:25] = 255
            Image.fromarray(m).save(root / "mask.png")
            rows = [
                {
                    "id": str(i),
                    "rgb": "rgb.png",
                    "mask": "mask.png",
                    "timestamp_ms": 1000 + i * 100,
                }
                for i in range(2)
            ]
            config = {"same_object_state": True, "views": rows}
            path = root / "config.json"
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "synchronization"):
                load_views(path)
            rows[1]["timestamp_ms"] = 1001
            rows[1]["calibration_valid"] = False
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "calibration"):
                load_views(path)


if __name__ == "__main__":
    unittest.main()
