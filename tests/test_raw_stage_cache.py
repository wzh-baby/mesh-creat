"""Exercise selective invalidation, retry, and non-mutating dry runs."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from raw_stage_cache import Stages


class RawCheckpointTests(unittest.TestCase):
    def test_failed_replacement_and_sibling_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root.parent / "episode.h5"
            calls = []
            failing = False

            def tube():
                calls.append("tube")
                (root / "tube.obj").write_text("partial" if failing else "mesh")
                if failing:
                    raise ValueError("invalid mesh")

            def rack():
                calls.append("rack")
                (root / "rack.obj").write_text("rack")

            def run(version, plan=False):
                cache = Stages(root, source, "same-recording", plan)
                cache.stage("rack", 1, [], ["rack.obj"], rack)
                cache.stage("tube", version, [], ["tube.obj"], tube)
                return [row["action"] for row in cache.decisions]

            self.assertEqual(run(1), ["run", "run"])
            self.assertEqual(run(1), ["reuse", "reuse"])
            manifest = root / "pipeline_manifest.json"
            previous = manifest.read_bytes()
            self.assertEqual(run(2, plan=True), ["reuse", "run"])
            self.assertEqual(manifest.read_bytes(), previous)
            failing = True
            with self.assertRaises(ValueError):
                run(2)
            self.assertEqual((root / "tube.obj").read_text(), "mesh")
            failing = False
            self.assertEqual(run(2), ["reuse", "run"])
            (root / "tube.obj").write_text("damaged")
            self.assertEqual(run(2), ["reuse", "run"])
            self.assertEqual(calls.count("rack"), 1)
            self.assertEqual(calls.count("tube"), 4)
