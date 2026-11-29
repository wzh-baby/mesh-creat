import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from compile_interaction import compile_interaction
from compile_collision import compile_collision
from interaction_contract import InteractionContractError, normalize_contract


def transform(tx=0, ty=0, tz=0):
    matrix = np.eye(4)
    matrix[:3, 3] = [tx, ty, tz]
    return matrix.tolist()


def write_mesh(path, kind="box"):
    mesh = trimesh.creation.cylinder(radius=0.04, height=0.15, sections=32) if kind == "cylinder" else trimesh.creation.box(extents=[0.08, 0.08, 0.08])
    mesh.export(path)


def screw_plan(root):
    return {
        "schema_version": 1,
        "mode": "structure_only",
        "root": "body",
        "parts": [
            {"name": "body", "visual": "body.obj", "rest_transform": transform(), "evidence": ["assembled frame"]},
            {"name": "cap", "visual": "cap.obj", "rest_transform": transform(tz=0.16), "evidence": ["detached frame"]},
        ],
        "joints": [{
            "name": "cap_thread", "parent": "body", "child": "cap", "type": "screw",
            "axis": [0, 0, 1], "evidence": ["relative rotation and lift"], "pitch_m": 0.004,
            "interface": {"turns": 3, "male_radius_m": 0.020, "female_radius_m": 0.024,
                          "ridge_height_m": 0.002, "clearance_m": 0.001, "engagement_height_m": 0.012},
        }],
    }


class InteractionContractTests(unittest.TestCase):
    def test_screw_contract_is_dimensioned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_mesh(root / "body.obj", "cylinder")
            write_mesh(root / "cap.obj", "cylinder")
            contract = normalize_contract(screw_plan(root), root)
            self.assertEqual(contract["status"], "passed")
            self.assertEqual(contract["relations"][0]["type"], "screw")
            self.assertAlmostEqual(contract["relations"][0]["pitch_m"], 0.004)

    def test_thread_diameter_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_mesh(root / "body.obj", "cylinder")
            write_mesh(root / "cap.obj", "cylinder")
            plan = screw_plan(root)
            plan["joints"][0]["interface"]["female_radius_m"] = 0.021
            with self.assertRaisesRegex(InteractionContractError, "THREAD_DIAMETER_MISMATCH"):
                normalize_contract(plan, root)

    def test_thread_feature_is_promoted_when_joint_is_omitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_mesh(root / "body.obj", "cylinder")
            write_mesh(root / "cap.obj", "cylinder")
            plan = screw_plan(root)
            plan["joints"] = []
            plan["features"] = [{
                "id": "body_thread", "kind": "thread", "part": "body", "mate_part": "cap",
                "pair_id": "cap_thread", "mode": "male", "axis": [0, 0, 1],
                "radius_m": 0.020, "ridge_height_m": 0.002, "pitch_m": 0.004, "turns": 3,
                "clearance_m": 0.001, "evidence": ["side view"],
            }]
            contract = normalize_contract(plan, root)
            self.assertEqual(contract["relations"][0]["source"], "feature_auto_promotion")
            self.assertEqual(contract["relations"][0]["type"], "screw")

    def test_non_exact_collision_policy_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_mesh(root / "body.obj")
            plan = {
                "schema_version": 1,
                "mode": "structure_only",
                "root": "body",
                "collision_policy": "convex_envelope",
                "parts": [{"name": "body", "visual": "body.obj"}],
            }
            with self.assertRaisesRegex(InteractionContractError, "NON_EXACT_COLLISION_POLICY"):
                normalize_contract(plan, root)

    def test_cabinet_drawer_and_button_relations_use_same_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("carcass", "door", "drawer", "button"):
                write_mesh(root / f"{name}.obj")
            parts = [
                {"name": "carcass", "visual": "carcass.obj", "rest_transform": transform(), "evidence": ["frame 0"]},
                {"name": "door", "visual": "door.obj", "rest_transform": transform(), "evidence": ["open frame"]},
                {"name": "drawer", "visual": "drawer.obj", "rest_transform": transform(tz=0.2), "evidence": ["pulled frame"]},
                {"name": "button", "visual": "button.obj", "rest_transform": transform(tz=0.4), "evidence": ["pressed frame"]},
            ]
            joints = [
                {"name": "door_hinge", "parent": "carcass", "child": "door", "type": "revolute", "axis": [0, 1, 0], "limits": [0, 1.57], "evidence": ["open frame"]},
                {"name": "drawer_slide", "parent": "door", "child": "drawer", "type": "prismatic", "axis": [0, 0, 1], "limits": [0, 0.2], "evidence": ["pulled frame"]},
                {"name": "button_press", "parent": "drawer", "child": "button", "type": "prismatic", "axis": [0, 0, 1], "limits": [0, 0.01], "evidence": ["pressed frame"]},
            ]
            plan = {"schema_version": 1, "mode": "structure_only", "root": "carcass", "parts": parts, "joints": joints}
            contract = normalize_contract(plan, root)
            self.assertEqual({r["type"] for r in contract["relations"]}, {"revolute", "prismatic"})

    def test_rocker_and_revolute_button_features_promote_to_revolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("base", "rocker", "scanner", "trigger"):
                write_mesh(root / f"{name}.obj")
            plan = {
                "schema_version": 1, "mode": "structure_only", "root": "base",
                "parts": [
                    {"name": "base", "visual": "base.obj", "rest_transform": transform(), "evidence": ["rgb"]},
                    {"name": "rocker", "visual": "rocker.obj", "rest_transform": transform(tz=.1), "evidence": ["rgb"]},
                ],
                "features": [{
                    "id": "rocker_operator", "kind": "rocker", "part": "rocker", "mate_part": "base",
                    "axis": [1, 0, 0], "origin": [0, 0, .1], "limits": [-.1, .1], "evidence": ["pressed rgb"],
                }],
            }
            contract = normalize_contract(plan, root)
            self.assertEqual(contract["relations"][0]["type"], "revolute")
            self.assertEqual(contract["relations"][0]["source"], "feature_auto_promotion")

    def test_slider_feature_contains_travel_operator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_mesh(root / "base.obj")
            write_mesh(root / "drawer.obj")
            plan = {
                "schema_version": 1, "mode": "structure_only", "root": "base",
                "parts": [
                    {"name": "base", "visual": "base.obj", "rest_transform": transform(), "evidence": ["closed rgb"]},
                    {"name": "drawer", "visual": "drawer.obj", "rest_transform": transform(tz=.1), "evidence": ["open rgb"]},
                ],
                "features": [{
                    "id": "drawer_operator", "kind": "slider", "part": "drawer", "mate_part": "base",
                    "axis": [0, 0, 1], "origin": [0, 0, .1], "travel_m": .1,
                    "length_m": .1, "width_m": .01, "height_m": .01, "evidence": ["open rgb"],
                }],
            }
            contract = normalize_contract(plan, root)
            self.assertEqual(contract["relations"][0]["type"], "prismatic")
            self.assertAlmostEqual(contract["relations"][0]["travel_m"], .1)

    def test_compile_without_mujoco_never_marks_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_mesh(root / "body.obj", "cylinder")
            write_mesh(root / "cap.obj", "cylinder")
            plan_path = root / "structure_plan.json"
            plan_path.write_text(json.dumps(screw_plan(root)))
            output = root / "asset"
            _, ready = compile_interaction(plan_path, output, skip_mujoco=True)
            self.assertFalse(ready)
            self.assertFalse(json.loads((output / "manifest.json").read_text())["ready_for_usdcraft"])

    def test_exact_collision_preserves_glb_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            visual = trimesh.creation.cylinder(radius=0.04, height=0.15, sections=24)
            visual.export(root / "part.glb")
            plan = {
                "schema_version": 1,
                "mode": "structure_only",
                "root": "part",
                "parts": [{"name": "part", "visual": "part.glb"}],
            }
            plan_path = root / "structure_plan.json"
            plan_path.write_text(json.dumps(plan))
            collision_root = root / "collision"
            compile_collision(plan_path, collision_root, mode="geometry_aligned")
            record = json.loads((collision_root / "collision_plan.json").read_text())["parts"][0]
            self.assertTrue(record["geometry_hash_matches"])
            self.assertEqual(record["source_vertices"], record["vertices"])
            self.assertEqual(record["source_faces"], record["faces"])
            self.assertEqual(record["max_abs_bound_delta_m"], 0.0)


if __name__ == "__main__":
    unittest.main()

