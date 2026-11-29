"""Exercise operator selection with independent calibrated pixel measurements."""

import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from articulation_fit import moved, select_motion, axial_motion
from articulation_geometry import box, housing_solid, sweep


class Cameras:
    size = np.array([0.5, 0.3, 0.35])

    def project(self, cam, p):
        p = np.asarray(p)
        x, y, z = p.T
        side = {"a": 0.25, "b": -0.65}[cam]
        return (
            np.stack([x + side * z, y - 0.42 * z], axis=-1) * 750 / (1.6 - z + side * x)
        )

    def on_front(self, c, xy, z):
        uv = np.asarray(xy) / 750
        side = {"a": 0.25, "b": -0.65}[c]
        x = (uv[:, 0] * (1.6 - z) - side * z) / (1 - uv[:, 0] * side)
        y = uv[:, 1] * (1.6 - z + side * x) + 0.42 * z
        return np.column_stack([x, y, np.full(len(x), z)])


class OperatorTests(unittest.TestCase):
    def setUp(self):
        self.cam = Cameras()
        self.bounds = np.array([[0.0, 0.0, 0.30], [0.4, 0.28, 0.35]])
        self.landmark = self.bounds[1].copy()

    def fit(self, kind, axis, qs, bad=False):
        pivot = self.bounds[0]
        axis = np.asarray(axis)
        states = []
        for i, q in enumerate(qs):
            p = moved(self.landmark, axis, pivot, q, kind)
            states.append(
                dict(
                    ref=i + 1,
                    fit={"a": self.cam.project("a", [p])[0]},
                    check={"b": self.cam.project("b", [p])[0] + (40 if bad else 0)},
                )
            )
        return select_motion(self.cam, self.landmark, self.bounds, states)

    def test_side_and_drop_down_hinges(self):
        for a in [[0, 1, 0], [1, 0, 0]]:
            m = self.fit("revolute", a, [-0.3, -0.7, -1.1])
            self.assertEqual(m["status"], "verified")
            np.testing.assert_allclose(m["axis"], a)
            self.assertEqual(m["type"], "revolute")

    def test_slider(self):
        m = self.fit("prismatic", [0, 0, 1], [0.02, 0.055, 0.09])
        self.assertEqual((m["status"], m["type"]), ("verified", "prismatic"))
        self.assertAlmostEqual(m["limits"][1], 0.09, places=4)

    def test_failed_holdout_and_static(self):
        for qs, bad in [([-0.4, -0.8], True), ([0.0, 0.0], False)]:
            self.assertEqual(
                self.fit("revolute", [0, 1, 0], qs, bad)["status"], "appearance_only"
            )

    def test_dial_requires_independent_phase(self):
        bounds = np.array([[0.13, 0.13, 0.30], [0.17, 0.17, 0.32]])
        center = bounds.mean(0)
        center[2] = bounds[1, 2]
        rows = []
        for ref, angle in enumerate([0.0, 0.5, 1.0]):
            pts = moved(
                center + np.array([[0, -0.018, 0], [0, 0.018, 0]]),
                [0, 0, 1],
                center,
                angle,
                "revolute",
            )
            rows.append(
                dict(
                    ref=ref,
                    fit={"a": self.cam.project("a", pts)},
                    check={"b": self.cam.project("b", pts)},
                )
            )
        self.assertEqual(axial_motion(self.cam, bounds, rows, 0)["status"], "verified")
        self.assertEqual(
            axial_motion(self.cam, bounds, rows[:1], 0)["status"], "appearance_only"
        )

    def test_cavity_and_intersection(self):
        dims = np.array([0.4, 0.3, 0.3])
        cavities = [dict(bounds=[[0.1, 0.1, 0.1], [0.9, 0.9, 1.1]])]
        pieces = []
        body = housing_solid(dims, [], cavities, pieces)
        self.assertAlmostEqual(sum(p.volume for p in pieces), body.volume, places=6)
        self.assertFalse(body.contains([[0.2, 0.15, 0.25]])[0])
        self.assertEqual(sweep({"body": body}, [])["status"], "passed")
        child = box(np.array([[0.19, 0.12, 0.22], [0.23, 0.16, 0.25]]))
        j = dict(
            name="slide",
            parent="body",
            child="part",
            type="prismatic",
            axis=[1, 0, 0],
            origin=[0, 0, 0],
            limits=[0, 0.2],
        )
        self.assertEqual(sweep({"body": body, "part": child}, [j])["status"], "failed")


class ObservationInputTests(unittest.TestCase):
    def test_survey_then_source_resolution_crops(self):
        import json
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from PIL import Image
        from types import SimpleNamespace
        import observe_structure_candidates as module

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "frame.png"
            Image.new("RGB", (128, 96)).save(photo)
            source = SimpleNamespace(
                cameras={"a": None, "b": None},
                reference="a",
                times=dict.fromkeys(("a", "b"), np.arange(60) * 33),
                audit={"sha256": "hash"},
            )

            def frames(requests, directory):
                return {
                    (c, t): dict(rgb=str(photo))
                    for c, indices in requests.items()
                    for t in indices
                }

            source.frames = frames

            def inference(out, name, images, prompt, schema):
                if name == "survey_selection":
                    return dict(
                        rest=3,
                        states=[12],
                        regions=[
                            dict(camera=c, box=[0.25, 0.25, 0.75, 0.75])
                            for c in ("a", "b")
                        ],
                        exclusions=[],
                    )
                self.assertEqual(len(images), 4)
                for p in images:
                    with Image.open(p) as im:
                        self.assertEqual(im.size, (64, 84))
                return dict(observations=json.dumps(dict(rest=3, parts=[])))

            with (
                patch.object(module, "EpisodeViews", return_value=source),
                patch.object(module, "infer", side_effect=inference),
            ):
                doc = module.observe(
                    root, dict(name="object", target_key="asset:1"), root / "out"
                )
            self.assertEqual(doc["source_sha256"], "hash")
            self.assertEqual(doc["target_key"], "asset:1")
