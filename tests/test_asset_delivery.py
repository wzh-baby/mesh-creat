import importlib.util
import json
import subprocess
import io
from contextlib import redirect_stdout
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sam3d_common import digest
from asset_delivery import deliver_batch, redeliver
from raw_stage_cache import Stages
from target_observations import propose, select_instances


class AssetDeliveryTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo runtime unavailable")
    def test_collision_only_uses_validated_geometry_and_can_redeliver(self):
        import numpy as np
        import trimesh
        from collision_delivery import export_asset
        from raw_asset_pipeline import finish_instance
        from tracking_spec import write_json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = Stages(root, Path("recording.h5"), "fixture", False)
            name = "object-01"
            folder = root / name
            geometry = folder / "refinement"
            geometry.mkdir(parents=True)
            mesh = trimesh.creation.box(extents=[.1, .05, .07])
            mesh.visual = trimesh.visual.TextureVisuals(
                uv=np.zeros((len(mesh.vertices), 2)), image=Image.new("RGB", (4, 4), "green"))
            mesh.export(geometry / "visual.glb")
            decision = folder / "decision/decision.json"
            write_json(decision, {"mode": "rigid"})
            write_json(folder / "asset/physics.json", {"record_id": "old-run"})
            target = {"name": name, "label": "textured box"}
            calls = []

            def stage(label, key, deps, patterns, action, **kwargs):
                if label != "refinement":
                    cache.stage(f"{name}/{label}", key, deps, [f"{name}/{p}" for p in patterns], action, **kwargs)

            def worker(runtime, script, *args):
                calls.append(script)
                self.assertEqual(script, "compile_interaction.py")
                subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" / script),
                                *map(str, args), "--mujoco-python", sys.executable, "--steps", "4"],
                               check=True, capture_output=True)

            def process(item):
                finish_instance(folder, item, stage, worker, {}, "agent", collision_only=True)

            index = deliver_batch(root, cache, [target], process, "agent", collision_only=True)
            self.assertEqual(calls, ["compile_interaction.py"])
            self.assertEqual(index["status"], "complete")
            path = root / index["objects"][name]["archive"]
            with ZipFile(path) as archive:
                members = archive.namelist()
                self.assertIn("visual.glb", members)
                self.assertIn("textures/basecolor-000.png", members)
                self.assertNotIn("physics.json", members)
                self.assertNotIn("model.usdz", members)
                self.assertEqual(json.loads(archive.read("validation.json"))["physics_estimation"], "skipped")
                collision = json.loads(archive.read("collision_plan.json"))
                for part in collision["parts"]:
                    self.assertIn(part["collision"], members)
                    self.assertTrue(set(part["components"]).issubset(members))
            path.unlink()
            self.assertEqual(redeliver(root)["status"], "complete")
            self.assertTrue(path.is_file())

            interaction = folder / "physics-interaction"
            write_json(interaction / "interaction_validation.json", {"status": "failed"})
            with self.assertRaisesRegex(ValueError, "Collision validation has not passed"):
                export_asset(folder / "structure/structure_plan.json", interaction, root / "forbidden")
            self.assertFalse((root / "forbidden").exists())

    def test_grounding_is_independent_of_motion_and_input_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "frame.jpg"
            Image.new("RGB", (101, 201)).save(photo)
            answer = dict(targets=[dict(label=label, role=role, observations=[
                dict(view=i, box=[0, .1, 1, .9]) for i in (0, 1)
            ]) for label, role in [("moving", "manipulated"), ("still", "stationary")]])
            for clocks in ({}, {"reference_frame": 42}):
                frames = [dict(rgb=str(photo), camera=i, frame=100+i, **clocks) for i in range(2)]
                with patch("target_observations.infer", return_value=answer):
                    targets = propose(frames, root, None)["targets"]
                self.assertEqual(len(select_instances(targets)), 2)
                chosen, = select_instances(targets, ["still"])
                self.assertEqual(chosen["name"], "object-02")
                self.assertEqual(chosen["observations"][1]["box"], [0, 20, 100, 180])
                key, value = ("reference_frame", 42) if clocks else ("frame", 101)
                self.assertEqual(chosen["observations"][1][key], value)
                with self.assertRaisesRegex(ValueError, "Unknown targets"):
                    select_instances(targets, ["object-03"])

    def test_rgbd_segmentation_failure_isolated_and_success_reused(self):
        from raw_asset_pipeline import run
        from tracking_spec import write_json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, out = root / "record.zip", root / "out"
            with ZipFile(source, "w") as archive:
                archive.writestr("metadata.json", json.dumps({"frame_count": 2, "color_intrinsics": {"fx": 10}}))
            inventory = {"targets": [{"label": label, "role": "stationary", "observations": []}
                                     for label in ["book", "cup"]]}
            attempts = []
            def mask_worker(args, **kwargs):
                name = args[-1]
                attempts.append(name)
                dest = out / name / "segmentation"
                dest.mkdir(parents=True)
                if name == "object-01":
                    write_json(dest / "targets.json", [{"error": "insufficient views"}])
                    return
                write_json(dest / "targets.json", [dict(name=name, label="cup", views=[])])
                Image.new("RGB", (640, 360)).save(dest / "targets.jpg")
            def process(target, output, cache, *args, **kwargs):
                name = target["name"]
                asset = output / name / "asset"
                asset.mkdir(exist_ok=True)
                groups = {"physics": ["visual.glb", "model.urdf", "model.usdz", "physics.json", "validation.json"],
                          "preview": ["collision-wireframe.png", "orthographic.jpg"]}
                for stage, members in groups.items():
                    for member in members:
                        (asset / member).write_text("fixture")
                    cache.entries[name + "/" + stage] = {"result": stage, "files": {
                        str((asset / member).relative_to(output)): digest(asset / member) for member in members}}
            with patch("raw_asset_pipeline.sample", return_value={"frames": []}), \
                 patch("target_observations.propose", return_value=inventory), \
                 patch("subprocess.run", mask_worker), patch("raw_asset_pipeline.process_object", process), \
                 redirect_stdout(io.StringIO()):
                run(source, out, fidelity=False)
                index = json.loads((out / "delivery.json").read_text())
                self.assertEqual(index["objects"]["object-01"]["processing"], "needs_review")
                self.assertEqual(index["objects"]["object-02"]["delivery"], "ready")
                self.assertEqual(json.loads((out / "pipeline_manifest.json").read_text())["status"], "partial")
                run(source, out, fidelity=False, selectors=["cup"])
                self.assertEqual(attempts, ["object-01", "object-02"])
                index = json.loads((out / "delivery.json").read_text())
                self.assertEqual(index["status"], "complete")
                self.assertEqual(set(index["objects"]), {"object-02"})

    def test_orbit_targets_share_scale_and_keep_ids(self):
        import orbit_asset_pipeline
        from tracking_spec import write_json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "record.mp4"
            source.write_bytes(b"fixture")
            cfg = root / "video.json"
            write_json(cfg, {"frame_step": 10, "scale_m_per_sfm_unit": .012})
            output = root / "out"
            output.mkdir()
            def sample(_, folder, step):
                folder.mkdir()
                Image.new("RGB", (16, 16)).save(folder / "000000.jpg")
            def register(_, folder):
                write_json(folder / "cameras.json", {"views": {"000000.jpg": {"K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}}})
            def segment(args, **kwargs):
                if Path(args[1]).name == "run_sam3d_multiview.py":
                    raise ValueError("stop before SAM3D")
                dest = Path(args[3])
                dest.mkdir()
                Image.new("L", (16, 16)).save(dest / "000000.png")
            def stop_at_surface(folder, config, recording):
                calls.append((folder.name, config["scale_m_per_sfm_unit"], recording))
                raise ValueError("insufficient silhouettes")
            calls = []
            inventory = {"targets": [dict(label=label, observations=[dict(frame=0, box=[0, 0, 10, 10])])
                                     for label in ("book", "cup")]}
            with patch("orbit_asset_pipeline.sample", sample), patch("orbit_asset_pipeline.register", register), \
                 patch("target_observations.propose", return_value=inventory), \
                 patch("orbit_surface.reconstruct", stop_at_surface), patch("subprocess.run", segment), \
                 patch.dict("os.environ", {"DATA_PYTHON": sys.executable, "MESH_PYTHON": sys.executable}):
                with self.assertRaisesRegex(RuntimeError, "insufficient silhouettes"):
                    orbit_asset_pipeline.run(source, output, cfg, False)
                self.assertEqual(calls, [("object-01", .012, output), ("object-02", .012, output)])
                calls.clear()
                with self.assertRaisesRegex(RuntimeError, "insufficient silhouettes"):
                    orbit_asset_pipeline.run(source, output, cfg, False, selectors=["cup"])
                self.assertEqual(calls, [("object-02", .012, output)])
                index = json.loads((output / "delivery.json").read_text())
                self.assertEqual(set(index["objects"]), {"object-02"})

                def make_surface(folder, config, recording):
                    pose = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]
                    write_json(folder / "surface/evidence.json", {"registered_poses": {"000000.jpg": pose}})

                with patch("orbit_surface.reconstruct", make_surface):
                    with self.assertRaisesRegex(RuntimeError, "stop before SAM3D"):
                        orbit_asset_pipeline.run(source, output, cfg, False, forced=["object-02"], selectors=["cup"])
                decision = json.loads((output / "object-02/decision/decision.json").read_text())
                self.assertEqual(decision["mode"], "rigid")

    def test_processing_packaging_and_scene_failures_are_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = Stages(root, Path("recording.h5"), "checksum", False)
            targets = [dict(name=f"object-{i:02d}", label="杯子") for i in range(1, 5)]
            def process(target):
                name = target["name"]
                if name == "object-02":
                    published = json.loads((root / "delivery.json").read_text())["objects"]["object-01"]
                    self.assertTrue((root / published["archive"]).is_file())
                    raise RuntimeError("physics failed")
                products = {"physics": ["visual.glb", "model.urdf", "model.usdz", "physics.json", "validation.json"],
                            "preview": ["collision-wireframe.png", "orthographic.jpg"]}
                if name == "object-03":
                    products["physics"].remove("physics.json")
                for stage, members in products.items():
                    files = [f"{name}/asset/{member}" for member in members]
                    for path in files:
                        (root / path).parent.mkdir(exist_ok=True, parents=True)
                        (root / path).write_bytes(name.encode())
                    cache.entries[f"{name}/{stage}"] = {"files": {p: digest(root / p) for p in files}, "result": name + stage}
            def scene(_):
                raise ValueError("pair failed")
            index = deliver_batch(root, cache, targets, process, False, scene)
            self.assertEqual(index["status"], "partial")
            self.assertEqual(index["objects"]["object-02"]["processing"], "failed")
            self.assertEqual(index["objects"]["object-03"]["processing"], "complete")
            self.assertEqual(index["objects"]["object-03"]["delivery"], "failed")
            self.assertEqual(index["scene_error"], "pair failed")
            with ZipFile(root / index["archive"]) as batch:
                self.assertIsNone(batch.testzip())
                manifest = json.loads(batch.read("asset_manifest.json"))
                self.assertEqual([o["id"] for o in manifest["objects"]], ["object-01", "object-04"])
            cache.entries.pop("package")
            def broken_batch(*_):
                raise OSError("batch unavailable")
            with patch("asset_delivery.pack_batch", broken_batch):
                index = deliver_batch(root, cache, targets, process, False)
            self.assertNotIn("archive", index)
            self.assertEqual(index["archive_error"], "batch unavailable")
            for name in ("object-01", "object-04"):
                with ZipFile(root / index["objects"][name]["archive"]) as archive:
                    self.assertEqual(archive.read("visual.glb"), name.encode())
            (root / index["objects"]["object-01"]["archive"]).unlink()
            index = redeliver(root)
            self.assertTrue((root / index["archive"]).is_file())
            self.assertEqual(index["objects"]["object-02"]["processing"], "failed")
            self.assertTrue((root / index["objects"]["object-01"]["archive"]).is_file())
