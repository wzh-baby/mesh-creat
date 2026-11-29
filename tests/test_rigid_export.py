"""Round-trip the files required for a rigid object delivery."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

DEPENDENCIES = ("trimesh", "open3d", "xatlas", "pxr", "coacd", "cv2", "PIL")


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in DEPENDENCIES), "mesh export dependencies required")
class RigidExportTests(unittest.TestCase):
    def test_print_is_baked_onto_retained_faces(self):
        import numpy as np
        import trimesh
        from export_rigid import bake_visual

        scene = trimesh.Scene()
        body = trimesh.creation.box()
        body.visual.vertex_colors = [0, 255, 0, 255]
        scene.add_geometry(body, node_name="body")
        label = trimesh.Trimesh(
            vertices=[[-.2,-.2,.501],[.2,-.2,.501],[.2,.2,.501],[-.2,.2,.501]],
            faces=[[0,1,2],[0,2,3]], process=False)
        label.visual.vertex_colors = [255, 0, 0, 255]
        scene.add_geometry(label, node_name="test_decal")
        with tempfile.TemporaryDirectory() as tmp, patch("export_rigid.ATLAS_SIZE", 128):
            path = Path(tmp) / "source.glb"
            scene.export(path)
            _, faces, _, _, _, texture, details = bake_visual(path)
            pixels = np.asarray(texture)
            self.assertEqual(len(faces), len(body.faces))
            self.assertEqual(details["texture_only"], ["test_decal"])
            self.assertGreater(details["decoration_texels"], 0)
            self.assertTrue((pixels == [255, 0, 0]).all(axis=2).any())
            self.assertTrue((pixels == [0, 255, 0]).all(axis=2).any())

    def test_geometry_and_material_round_trip(self):
        import numpy as np
        from PIL import Image
        from pxr import Usd, UsdGeom
        import trimesh

        from export_rigid import export_rigid
        from rigid_usd import inspect_rigid_usdz

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.glb"
            mesh = trimesh.creation.icosphere(subdivisions=1)
            colors = np.full((len(mesh.vertices), 4), 255, dtype=np.uint8)
            colors[:, :3] = np.rint((mesh.vertices + 1) * 127.5).astype(np.uint8)
            mesh.visual.vertex_colors = colors
            mesh.export(source)
            bundle = root / "rigid"
            with patch("export_rigid.ATLAS_SIZE", 256):
                data = export_rigid(source, bundle, name="test", meters_per_unit=.04)
            self.assertEqual({file.name for file in bundle.iterdir()},
                             {"test.obj", "test.obj.mtl", "test.png", "test.usdz"})
            self.assertEqual(data["triangles"], len(mesh.faces))
            obj = (bundle / "test.obj").read_text().splitlines()
            self.assertEqual(obj[0], "mtllib test.obj.mtl")
            self.assertIn("map_Kd test.png", (bundle / "test.obj.mtl").read_text())
            self.assertEqual(sum(x.startswith("vn ") for x in obj), len(mesh.vertices))
            with Image.open(bundle / "test.png") as png:
                self.assertEqual(png.mode, "RGB")
                self.assertGreater(np.asarray(png).std(), 5)

            obj_indices = [[row.split("/") for row in line[2:].split()]
                           for line in obj if line.startswith("f ")]
            obj_indices = np.asarray(obj_indices, dtype=int) - 1
            np.testing.assert_array_equal(obj_indices[:, :, 0], mesh.faces)
            obj_uv = np.array([line[3:].split() for line in obj if line.startswith("vt ")], dtype=float)
            self.assertGreater(len(obj_uv), 0)
            self.assertGreaterEqual(obj_indices[:, :, 1].min(), 0)
            self.assertLess(obj_indices[:, :, 1].max(), len(obj_uv))
            usd_path = bundle / "test.usdz"
            self.assertEqual(inspect_rigid_usdz(usd_path), 1)
            stage = Usd.Stage.Open(str(usd_path))
            self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), .04)
            self.assertTrue(stage.GetPrimAtPath("/Asset/Material/BaseColor").GetAttribute("inputs:file").Get().resolvedPath)
            self.assertRaises(FileExistsError, export_rigid, source, bundle)
