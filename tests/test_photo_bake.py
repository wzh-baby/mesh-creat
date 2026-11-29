"""Regression tests for evidence ownership, conservative fallback and physics handoff."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bake_asset_photos import bake_asset, source_paint
from compile_collision import _geometry_source
from photo_bake import View, bake_part, raster


def panel():
    g = trimesh.creation.box(extents=[1, 1, 0.12])
    g.visual = trimesh.visual.TextureVisuals(
        uv=np.full((len(g.vertices), 2), 0.5),
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.new("RGB", (4, 4), "blue")
        ),
    )
    return g


class PhotoBakeTests(unittest.TestCase):
    def test_zbuffer_nearest_triangle_and_interpolation(self):
        corners = np.array([[0.0, 0], [8, 0], [0, 8]])
        ids, d, b = raster(
            np.tile(corners, (2, 1)),
            np.array([2, 2, 2, 1, 2, 1]),
            np.arange(6).reshape(2, 3),
            (9, 9),
        )
        self.assertEqual(ids[2, 2], 1)
        self.assertAlmostEqual(d[2, 2], 1 / 0.875, places=6)
        np.testing.assert_allclose(
            b[2, 2], [0.5 / 0.875, 0.125 / 0.875, 0.25 / 0.875], atol=1e-6
        )
        self.assertEqual(ids[8, 8], -1)

    def test_photo_mask_excludes_foreground_and_hidden_side(self):
        mesh = panel()
        img = np.full((128, 128, 3), [255, 0, 0], np.uint8)
        img[:, 64:] = [0, 255, 0]
        mask = np.full((128, 128), 255, np.uint8)
        mask[:, 62:] = 0
        k = np.array([[90.0, 0, 64], [0, 90.0, 64], [0, 0, 1.0]])
        t = np.eye(4)
        t[2, 3] = 2
        v = View("left", 7, img, k, t, valid={"*": mask})
        v.prepare({"target": mesh})
        _, im, rep, tri, _, direct, _ = bake_part(
            "target", mesh, [v], 96, source_paint(mesh)
        )
        self.assertTrue(direct.any())
        self.assertTrue((mesh.face_normals[tri[direct], 2] < -0.9).all())
        self.assertEqual(np.asarray(im)[:, :, 1].max(), 0)
        self.assertAlmostEqual(
            sum(
                rep[k]
                for k in [
                    "photo_area_fraction",
                    "source_area_fraction",
                    "completion_area_fraction",
                ]
            ),
            1,
        )

    def test_legacy_fallback_and_structured_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            struct = root / "structure"
            struct.mkdir()
            g = panel()
            src = struct / "panel.glb"
            g.export(src)
            original = src.read_bytes()
            cfg = root / "views.json"
            cfg.write_text(json.dumps({"views": []}))
            result = bake_asset(src, cfg, root / "fallback")
            self.assertEqual(result["mode"], "source_preserved")
            self.assertEqual((root / "fallback/panel.glb").read_bytes(), original)
            self.assertTrue(list((root / "fallback").glob("*.png")))
            k = np.array([[95.0, 0, 64], [0, 95.0, 64], [0, 0, 1.0]])
            mat = np.eye(4)
            mat[2, 3] = 2
            pts = np.array([[x, y, -0.06] for x in [-0.3, 0.3] for y in [-0.3, 0.3]])
            cam = pts + mat[:3, 3]
            pixels = (cam @ k.T)[:, :2] / cam[:, 2, None]
            rgb = np.full((128, 128, 3), 210, np.uint8)
            cv2.imwrite(str(root / "rgb.png"), rgb)
            mask = np.zeros(rgb.shape[:2], np.uint8)
            mask[41:87, 41:87] = 255
            cv2.imwrite(str(root / "mask.png"), mask)
            row = dict(
                camera="mobile",
                frame=42,
                intrinsics=k.tolist(),
                rgb="rgb.png",
                mask="mask.png",
                camera_from_asset=mat.tolist(),
                check_points=[
                    dict(xyz=q.tolist(), pixel=p.tolist()) for q, p in zip(pts, pixels)
                ],
            )
            cfg.write_text(json.dumps({"views": [row]}))
            plan = struct / "structure_plan.json"
            plan.write_text(
                json.dumps(
                    {
                        "assembled_visual": "asset.glb",
                        "parts": [
                            dict(
                                name="part",
                                visual="panel.glb",
                                rest_transform=np.eye(4).tolist(),
                            )
                        ],
                    }
                )
            )
            result = bake_asset(plan, cfg, root / "appearance")
            self.assertEqual(result["mode"], "registered_rgb")
            p = json.loads(plan.read_text())["parts"][0]
            self.assertTrue(_geometry_source(plan, p, src).is_file())
            new = trimesh.load(src, force="mesh", process=False)
            np.testing.assert_allclose(new.triangles, g.triangles, atol=1e-7)
            png = root / "appearance" / result["parts"]["part"]["base_color"]
            np.testing.assert_array_equal(
                np.asarray(Image.open(png)),
                np.asarray(new.visual.material.baseColorTexture),
            )
            row["check_points"][0]["pixel"] = [1, 1]
            cfg.write_text(json.dumps({"views": [row]}))
            result = bake_asset(src, cfg, root / "rejected")
            self.assertEqual(result["registration"][0]["status"], "failed_pose_check")
