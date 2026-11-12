"""Integration boundaries: semantic completeness, synchronization and no leakage."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from reconstruct import build_plan, candidate_score


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.episode = self.root / "episode"
        self.episode.mkdir()
        source = self.root / "episode.hdf5"
        with h5py.File(source, "w") as f:
            f.create_group("dataset/meta").attrs["任务物品的种类"] = ["打气筒", "杯子"]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        (self.episode / "audit.json").write_text(
            json.dumps({"source": str(source), "sha256": digest})
        )
        (self.episode / "calibration.json").write_text("{}")
        (self.episode / "cross_camera_calibration").mkdir()
        for name in ["camera_to_RGBD0.json", "transform_convention_check.json"]:
            (self.episode / "cross_camera_calibration" / name).write_text("{}")
        (self.episode / "timestamps").mkdir()
        self.masks = self.root / "masks"
        self.depth = self.episode / "depth"
        objects = []
        for i, name in enumerate(["打气筒", "杯子"], 1):
            obj = {
                "object_id": i,
                "target_key": f"任务物品的种类:{i-1}",
                "name": name,
                "streams": {},
            }
            for camera in ["RGBD_0_color", "RGBD_1_color"]:
                folder = self.root / "seeds" / f"object_{i:03}" / f"{camera}_000000"
                folder.mkdir(parents=True)
                Image.new("L", (10, 10), 255).save(folder / "mask.png")
                Image.new("RGB", (10, 10)).save(folder / "rgb.png")
                obj["streams"][camera] = [
                    {"frame_index": 0, "mask_path": str(folder / "mask.png")}
                ]
                dest = self.masks / "objects" / f"object_{i:03}" / camera / "masks"
                dest.mkdir(parents=True)
                for frame in [0, 1, 2]:
                    Image.new("L", (10, 10), 255).save(dest / f"{frame:06}.png")
            objects.append(obj)
        for camera, timestamps in [
            ("RGBD_0_color", [1000, 1033, 1066]),
            ("RGBD_1_color", [967, 1000, 1033]),
        ]:
            np.savetxt(
                self.episode / "timestamps" / f"{camera}.csv",
                np.c_[np.arange(3), timestamps],
                delimiter=",",
                header="index,timestamp",
                comments="",
                fmt="%d",
            )
            dest = self.depth / camera.removesuffix("_color")
            dest.mkdir(parents=True)
            for i in range(3):
                np.savez(dest / f"frame_{i:06}.npz", color_depth=np.ones((10, 10)))
        self.prompts = self.root / "prompts.json"
        self.prompts.write_text(json.dumps({"source": str(source), "objects": objects}))
        self.config = {
            "episode": "episode",
            "prompts": "prompts.json",
            "masks": "masks",
            "output": "result",
            "fit_frame": 0,
            "validation_frames": [1],
            "static_validation": True,
            "depth_roots": ["depth"],
        }
        self.path = self.root / "config.json"
        self.save()

    def tearDown(self):
        self.tmp.cleanup()

    def save(self):
        self.path.write_text(json.dumps(self.config))

    def test_all_semantic_objects_and_time_alignment(self):
        plan = build_plan(self.path)
        self.assertEqual([x["name"] for x in plan["objects"]], ["打气筒", "杯子"])
        self.assertEqual(
            plan["objects"][0]["fit_camera_frames"],
            {"RGBD_0_color": 0, "RGBD_1_color": 1},
        )
        self.assertEqual(len(plan["objects"][0]["candidates"]), 2)
        self.assertNotEqual(
            plan["objects"][0]["mask_directory"], plan["objects"][1]["mask_directory"]
        )
        self.assertFalse((self.root / "result").exists())

    def test_dropping_semantic_target_is_rejected(self):
        prompts = json.loads(self.prompts.read_text())
        prompts["objects"].pop()
        self.prompts.write_text(json.dumps(prompts))
        with self.assertRaisesRegex(ValueError, "semantic targets"):
            build_plan(self.path)

    def test_depth_must_match_synchronized_frame(self):
        (self.depth / "RGBD_1/frame_000001.npz").unlink()
        with self.assertRaisesRegex(ValueError, "synchronized fitting depth"):
            build_plan(self.path)

    def test_later_reviewed_candidate_with_no_stereo_depth(self):
        prompts = json.loads(self.prompts.read_text())
        seeds = prompts["objects"][0]["streams"]["RGBD_0_color"]
        seeds.append({**seeds[0], "frame_index": 2})
        self.prompts.write_text(json.dumps(prompts))
        self.config["depth_roots"] = []
        self.config["allow_incomplete_depth"] = True
        self.config["objects"] = {
            "任务物品的种类:0": {
                "candidate_cameras": ["RGBD_0_color"],
                "candidate_frame": 2,
            }
        }
        self.save()
        first, second = build_plan(self.path)["objects"]
        self.assertEqual(first["candidates"][0]["frame"], 2)
        self.assertEqual(second["candidates"][0]["frame"], 0)
        self.assertEqual(first["depth_roots"], [])

    def test_unknown_override_and_wrist_camera_are_rejected(self):
        self.config["objects"] = {"not_in_hdf5": {}}
        self.save()
        with self.assertRaisesRegex(ValueError, "Unknown object"):
            build_plan(self.path)
        del self.config["objects"]
        self.config["fit_cameras"] = ["RGBD_0_color", "RGB_Camera3"]
        self.save()
        with self.assertRaisesRegex(ValueError, "fixed cameras"):
            build_plan(self.path)

    def test_motion_assumption_must_be_explicit(self):
        del self.config["static_validation"]
        self.save()
        with self.assertRaisesRegex(ValueError, "static_validation"):
            build_plan(self.path)

    def test_shared_legacy_masks_cannot_mix_two_objects(self):
        self.config["mask_layout"] = "legacy"
        self.save()
        with self.assertRaisesRegex(ValueError, "single semantic object"):
            build_plan(self.path)

    def test_candidate_score_does_not_use_holdout_or_reference(self):
        rows = [
            {
                "reference_frame": 0,
                "camera": c,
                "status": "evaluated",
                "silhouette_iou": 0.7,
                "depth_median_abs_mm": 10,
            }
            for c in ["RGBD_0_color", "RGBD_1_color"]
        ]
        report = {"records": rows, "reference_fscore": 0.99}
        before = candidate_score(report, 0, ["RGBD_0_color", "RGBD_1_color"])
        report["records"] += [
            {
                "reference_frame": 1,
                "camera": "RGBD_0_color",
                "silhouette_iou": 1,
                "status": "evaluated",
            }
        ]
        report["reference_fscore"] = 0
        self.assertEqual(
            before, candidate_score(report, 0, ["RGBD_0_color", "RGBD_1_color"])
        )
        self.assertAlmostEqual(before["cost"], 0.304)

    def test_missing_depth_requires_opt_in_and_does_not_lower_cost(self):
        cameras = ["RGBD_0_color", "RGBD_1_color"]
        rows = [
            {
                "reference_frame": 0,
                "camera": camera,
                "status": "evaluated",
                "silhouette_iou": 0.8,
                "depth_median_abs_mm": 10.0,
            }
            for camera in cameras
        ]
        complete = candidate_score({"records": rows}, 0, cameras)
        rows[1]["depth_median_abs_mm"] = None
        with self.assertRaisesRegex(ValueError, "No valid RGBD depth overlap"):
            candidate_score({"records": rows}, 0, cameras)
        partial = candidate_score(
            {"records": rows}, 0, cameras, allow_incomplete_depth=True
        )
        self.assertEqual(partial["fit_depth_unavailable"], ["RGBD_1_color"])
        self.assertGreater(partial["cost"], complete["cost"])


if __name__ == "__main__":
    unittest.main()
