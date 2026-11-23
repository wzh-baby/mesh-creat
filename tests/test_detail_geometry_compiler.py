import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from detail_geometry_compiler import (  # noqa: E402
    _handle_loop,
    audit_generation,
    enclosed_holes,
)


class DetailGeometryCompilerTests(unittest.TestCase):
    def test_enclosed_hole_is_distinguished_from_outside_background(self):
        mask = np.zeros((100, 120), dtype=np.uint8)
        mask[10:90, 10:110] = 1
        mask[35:65, 50:70] = 0
        holes = enclosed_holes(mask, min_area=20)
        self.assertEqual(len(holes), 1)
        self.assertEqual(holes[0]["bbox_xywh"], [50, 35, 20, 30])

    def test_handle_candidate_has_finite_closed_segments(self):
        mesh = _handle_loop([0, 0, 0], 0.2, 0.4, 0.0, 0.02)
        self.assertGreater(len(mesh.faces), 0)
        self.assertTrue(np.isfinite(mesh.vertices).all())
        self.assertGreater(mesh.extents[0], 0.1)
        self.assertGreater(mesh.extents[1], 0.2)

    def test_strict_audit_blocks_unresolved_whole_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mesh = trimesh.creation.box()
            mesh_path = root / "mesh.glb"
            mesh.export(mesh_path)
            rgb = np.zeros((100, 120, 3), dtype=np.uint8)
            mask = np.zeros((100, 120), dtype=np.uint8)
            mask[10:90, 10:110] = 255
            mask[35:65, 50:70] = 0
            rgb_path, mask_path = root / "rgb.png", root / "mask.png"
            Image.fromarray(rgb).save(rgb_path)
            Image.fromarray(mask).save(mask_path)
            run_dir = root / "anchor-front" / "consensus-seed42"
            run_dir.mkdir(parents=True)
            mesh.export(run_dir / "mesh.glb")
            run = {
                "anchor": "front",
                "views": [{
                    "id": "front", "rgb": str(rgb_path), "mask": str(mask_path),
                    "crop_xyxy": [0, 0, 120, 100],
                }],
            }
            (run_dir / "run.json").write_text(json.dumps(run))
            manifest = {"runs": [{"directory": str(run_dir), "mode": "consensus", "seed": 42}]}
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(RuntimeError):
                audit_generation(root, root / "detail", strict=True, min_area=20)


if __name__ == "__main__":
    unittest.main()
