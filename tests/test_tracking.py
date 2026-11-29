"""Regression coverage for semantic selection, identity and legacy compatibility."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tracking_spec import semantic_targets, load_spec, object_directory, validate_seed


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "episode.hdf5"

    def tearDown(self):
        self.temp.cleanup()

    def create_source(self, attributes):
        with h5py.File(self.source, "w") as handle:
            meta = handle.create_group("dataset/meta")
            for key, value in attributes.items():
                meta.attrs[key] = value

    def test_single_and_multiple_roles(self):
        self.create_source(
            {"容器种类": ["杯子"], "杯子种类": ["杯子"], "使用的手": ["双手"]}
        )
        objects = semantic_targets(self.source)
        self.assertEqual(len(objects), 2)
        self.assertNotEqual(objects[0]["target_key"], objects[1]["target_key"])
        self.create_source({"任务物品的种类": ["打气筒"]})
        self.assertEqual(
            [obj["name"] for obj in semantic_targets(self.source)], ["打气筒"]
        )

    def test_select_one_instance_in_unfamiliar_metadata(self):
        self.create_source({"货柜": ["甲", "乙"], "新餐具种类": ["碟"]})
        target = semantic_targets(self.source, "货柜:1")[0]
        self.assertEqual((target["name"], target["value_index"]), ("乙", 1))
        with self.assertRaises(ValueError):
            semantic_targets(self.source, "货柜:2")

    def test_missing_semantics_rejected(self):
        self.create_source({"使用的手": ["右手"]})
        with self.assertRaises(ValueError):
            semantic_targets(self.source)

    def test_missing_second_target_rejected(self):
        self.create_source({"容器种类": ["壶"], "杯子种类": ["杯"]})
        objects = semantic_targets(self.source)
        objects[0]["streams"] = {
            "RGBD_0_color": [{"frame_index": 0, "points": [[2, 2]], "labels": [1]}]
        }
        path = self.root / "prompts.json"
        path.write_text(
            json.dumps({"source": str(self.source), "objects": objects[:1]})
        )
        with self.assertRaises(ValueError):
            load_spec(path)

    def test_legacy_paths_and_validation(self):
        path = self.root / "prompts.json"
        path.write_text(
            json.dumps(
                {
                    "object_id": 2,
                    "streams": {
                        "RGBD_0_color": [
                            {"frame_index": 0, "points": [[2, 2]], "labels": [1]}
                        ]
                    },
                }
            )
        )
        _, objects, legacy = load_spec(path)
        self.assertTrue(legacy)
        self.assertEqual(object_directory(self.root, objects[0], legacy), self.root)
        validate_seed(objects[0]["streams"]["RGBD_0_color"][0], [10, 10], 5)
        with self.assertRaises(ValueError):
            validate_seed(
                {"frame_index": 0, "points": [[float("nan"), 2]], "labels": [1]},
                [10, 10],
                5,
            )

    def test_object_ids_follow_returned_order(self):
        import torch
        from run_sam2 import propagate

        class Predictor:
            def propagate_in_video(self, state, **kwargs):
                yield 0, [2, 1], torch.tensor([[[[-1.0]]], [[[1.0]]]])

        objects = [
            {"object_id": value, "streams": {"cam": [{"frame_index": 0}]}}
            for value in [1, 2]
        ]
        result = list(propagate(Predictor(), None, objects, "cam"))
        self.assertTrue(result[0][2].item())
        self.assertFalse(result[1][2].item())


if __name__ == "__main__":
    unittest.main()
