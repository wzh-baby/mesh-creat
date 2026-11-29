"""Cover direct RGB-D input, stable placement selection and metric mass estimates."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import cv2
import h5py
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from articulation_views import EpisodeViews
from check_camera_frames import fixed_streams, read_timestamps, sync_tolerance
from inspect_episode import read_json_dataset
from raw_stage_cache import choose_output
from raw_recording import sample
from raw_rigid_delivery import estimate


class RawAssetTests(unittest.TestCase):
    def test_hdf5_calibration_json_layouts(self):
        with tempfile.TemporaryDirectory() as tmp, h5py.File(Path(tmp) / "input.h5", "w") as h:
            for key, value in (("scalar", b'{"left_to_color": 1}'),
                               ("vector", [b'{"left_to_color": 1}'])):
                self.assertEqual(read_json_dataset(h.create_dataset(key, data=value)), {"left_to_color": 1})

    def test_clip_camera_discovery_and_submillisecond_sync_boundary(self):
        cameras = ["RGBD_0_color", "RGBD_1_color", "RGBD_2_color"]
        audit = {"streams": dict.fromkeys(cameras), "synchronization": {}}
        self.assertEqual(fixed_streams(audit), cameras[:2])
        self.assertEqual(sync_tolerance(audit), 20)
        audit.update(rig_color_streams=cameras)
        audit["synchronization"]["tolerance_ms"] = 5
        self.assertEqual(fixed_streams(audit), cameras)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "timestamps").mkdir()
            (base / "timestamps/RGBD_2_color.csv").write_text(
                "frame_index,timestamp_raw\n0,105.125\n1,205.25\n"
            )
            views = EpisodeViews.__new__(EpisodeViews)
            views.reference = cameras[0]
            views.times = {cameras[0]: np.array([100.125, 200.125]),
                           cameras[2]: read_timestamps(base, cameras[2])}
            views.tolerance_ms = sync_tolerance(audit)
            self.assertEqual(views.index(cameras[2], 0), (0, 105.125))
            with self.assertRaisesRegex(ValueError, "no synchronized image"):
                views.index(cameras[2], 1)

    def test_repeated_run_preserves_previous_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "record"
            base.mkdir()
            marker = base / "assets.zip"
            marker.write_bytes(b"previous")
            source = Path(tmp) / "record.zip"
            self.assertNotEqual(choose_output(source, base, True, "abcd"), base)
            self.assertEqual(marker.read_bytes(), b"previous")

    def test_raw_zip_decodes_rgb_depth_scale_and_vertical_flip(self):
        rgb = np.arange(24, dtype="uint8").reshape(2, 2, 2, 3)
        depth = np.arange(8, dtype="<u2").reshape(2, 2, 2)
        meta = {
            "frame_count": 2,
            "stream": {
                "width": 2,
                "height": 2,
                "depth_scale_m": 0.001,
                "depth_aligned_to_color": True,
                "image_transform": "vertical flip",
            },
            "color_intrinsics": {"fx": 5, "fy": 5, "ppx": 1, "ppy": 1},
            "files": {"rgb_binary": "rgb.bin", "depth_binary": "depth.bin"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(root / "record.zip", "w") as archive:
                archive.writestr("session/metadata.json", json.dumps(meta))
                archive.writestr("session/rgb.bin", rgb.tobytes())
                archive.writestr("session/depth.bin", depth.tobytes())
            row = sample(root / "record.zip", root / "frames")["frames"][1]
            np.testing.assert_array_equal(
                cv2.imread(row["rgb"])[:, :, ::-1], rgb[1, ::-1]
            )
            np.testing.assert_allclose(np.load(row["depth"]), depth[1, ::-1] * 0.001)

    def test_metric_closed_mesh_estimates_scaling_and_center(self):
        body = trimesh.creation.box(extents=[0.1, 0.2, 0.3])
        body.apply_translation([0.04, 0.06, 0.15])
        record = estimate(body)
        self.assertAlmostEqual(record["mass_kg"], 6.0)
        np.testing.assert_allclose(record["center_of_mass_m"], [0.04, 0.06, 0.15])
        np.testing.assert_allclose(
            np.diag(record["inertia_kg_m2"]), [0.065, 0.05, 0.025]
        )


if __name__ == "__main__":
    unittest.main()
