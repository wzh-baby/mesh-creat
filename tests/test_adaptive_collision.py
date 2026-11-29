import json
import sys
import tempfile
import unittest
from pathlib import Path

import manifold3d
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from adaptive_collision import as_mesh, optimize, single_hull_cover
from compile_collision import compile_collision
from rigid_physics_plan import candidate_bundle, rigid_plan


class AdaptiveCollisionTests(unittest.TestCase):
    def test_metric_budget_cache_and_convex_support(self):
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.04)
        with tempfile.TemporaryDirectory() as temp:
            shapes, first = optimize(mesh, 1, convex=True, cache=temp)
            _, repeated = optimize(mesh, 1, convex=True, cache=temp)
            _, scaled = optimize(mesh, 0.1, convex=True, cache=temp)
            _, close = optimize(mesh, 1, clearance=0.0001, convex=True, cache=temp)
            self.assertFalse(first["cache_hit"])
            self.assertTrue(repeated["cache_hit"])
            self.assertFalse(scaled["cache_hit"])
            self.assertLess(close["contact_budget_m"], first["contact_budget_m"])
            self.assertTrue(shapes[0].is_convex)
            self.assertLessEqual(
                first["max_hull_inward_bound_m"], first["contact_budget_m"]
            )

    def test_shallow_dent_has_certified_cover(self):
        cube = manifold3d.Manifold.cube((1, 1, 1), True)
        cutter = manifold3d.Manifold.cube((.1, .1, .1), True)
        self.assertIsNotNone(single_hull_cover(cube - cutter.translate((.54999, 0, 0)), .001))
        self.assertIsNone(single_hull_cover(cube - cutter.translate((.53, 0, 0)), .001))

    def test_named_and_explicit_visual_roles(self):
        from visual_roles import decoration

        self.assertFalse(decoration("label_holder"))
        self.assertFalse(decoration("front_label", {"role": "structural"}))
        self.assertTrue(decoration("geometry_2", {"role": "decal"}))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = trimesh.Scene()
            for index, name in enumerate(("base", "label_holder", "side_sticker.001")):
                mesh = trimesh.creation.box((.02, .02, .01))
                mesh.apply_translation([index * .025, 0, 0])
                scene.add_geometry(mesh, node_name=name)
            scene.export(root / "scene.glb")
            plan = root / "plan.json"
            plan.write_text(json.dumps(rigid_plan(root / "scene.glb", meters_per_unit=1)))
            dest = compile_collision(plan, root / "out")
            part = json.loads((dest / "collision_plan.json").read_text())["parts"][0]
            self.assertEqual(part["texture_only"], ["side_sticker.001"])
            self.assertEqual([s["group"] for s in part["components"]], ["base", "label_holder"])

    def test_candidates_checked_against_final_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mesh = trimesh.creation.box(extents=[.04, .03, .05])
            visual, cell = root / "visual.glb", root / "cell.obj"
            mesh.export(visual)
            mesh.export(cell)
            spec = rigid_plan(visual, meters_per_unit=1)
            spec["parts"][0]["collision_candidates"] = candidate_bundle(visual, [cell])
            plan = root / "plan.json"
            plan.write_text(json.dumps(spec))
            def compile_to(name):
                result = compile_collision(plan, root / name, cache=root / "cache")
                return json.loads((result / "collision_plan.json").read_text())["parts"][0]
            self.assertEqual(compile_to("original")["component_source"], "verified_geometry_candidates")
            mesh.apply_scale([1, 1, 2])
            mesh.export(visual)
            final = compile_to("refined")
            self.assertEqual(final["component_source"], "final_mesh_changed")
            collision = trimesh.load(root / "refined" / final["collision"], force="mesh")
            np.testing.assert_allclose(collision.extents, mesh.extents)
            # Same bounding box and outer projections, but a solid candidate seals the cavity.
            block = manifold3d.Manifold.cube((.08, .08, .08), True)
            cavity = manifold3d.Manifold.cube((.05, .05, .08), True).translate((0, 0, .02))
            as_mesh(block - cavity).export(visual)
            as_mesh(block).export(cell)
            spec["parts"][0]["collision_candidates"] = candidate_bundle(visual, [cell])
            plan.write_text(json.dumps(spec))
            self.assertEqual(compile_to("cup")["component_source"], "candidate_depth_mismatch")

    def test_channel_clearance_and_sheet(self):
        outer = manifold3d.Manifold.cube((0.08, 0.04, 0.04), True)
        cavity = manifold3d.Manifold.cube((0.06, 0.06, 0.02), True)
        channel = as_mesh(outer - cavity)
        pieces, _ = optimize(channel, 1)
        self.assertGreater(len(pieces), 1)
        from scipy.spatial import ConvexHull

        for piece in pieces:
            self.assertGreater(ConvexHull(piece.vertices).equations[:, 3].max(), 0.009)
        sheet = trimesh.Trimesh(
            [[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]], [[0, 1, 2], [0, 2, 3]]
        )
        proxies, report = optimize(sheet, 1)
        self.assertTrue(all(p.is_volume for p in proxies))
        self.assertLess(proxies[0].extents[2], report["contact_budget_m"])

    def test_default_cli_data_preserves_scene_instances(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = trimesh.Scene()
            for offset in (0, 0.1):
                transform = np.eye(4)
                transform[0, 3] = offset
                scene.add_geometry(
                    trimesh.creation.box((0.01, 0.02, 0.03)), transform=transform
                )
            scene.export(root / "scene.glb")
            plan = root / "plan.json"
            plan.write_text(
                json.dumps(rigid_plan(root / "scene.glb", meters_per_unit=1))
            )
            dest = compile_collision(plan, root / "out")
            record = json.loads((dest / "collision_plan.json").read_text())["parts"][0]
            self.assertEqual(len(record["components"]), 2)
            mesh = trimesh.load(dest / record["collision"], force="mesh")
            self.assertAlmostEqual(mesh.extents[0], 0.11, places=6)
