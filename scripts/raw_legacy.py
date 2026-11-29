"""Evidence available in raw recording outputs produced before stage manifests."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from calibrated_recording import sample_episode
from raw_recording import sample
from raw_stage_cache import read
from sam3d_common import digest


def recording_matches(source, output, sha):
    rows = read(output / "recording.json")
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "frames"
        if source.suffix.lower() == ".zip":
            fresh = sample(source, dest)
        else:
            if read(output / "inspect/audit.json")["sha256"] != sha:
                return False
            fresh = sample_episode(output / "inspect", dest, source)
        if len(fresh["frames"]) != len(rows["frames"]):
            return False
        for expected, old in zip(fresh["frames"], rows["frames"]):
            for field in ("rgb", "depth") if "depth" in expected else ("rgb",):
                if digest(expected[field]) != digest(old[field]):
                    return False
                expected[field] = old[field]
        return fresh == rows


def conditions_match(folder, target, hull, prepare_depth):
    cfg = read(folder / "conditions.json")
    if (
        cfg["object"] != target["name"]
        or cfg.get("verification_views", []) != target.get("verification_views", [])
        or cfg["seeds"] != [42]
        or cfg["quality"]
        != {"texture_size": 1024, "simplify": 0.95, "fill_holes": False}
    ):
        return False
    fresh = deepcopy(target)
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        if hull:
            hull(fresh, dest)
            with np.load(dest / "hull.npz") as a, np.load(folder / "hull.npz") as b:
                if any(not np.array_equal(a[k], b[k]) for k in a):
                    return False
        else:
            prepare_depth(fresh["views"], dest)
        for new, old in zip(fresh["views"], cfg["views"], strict=True):
            if digest(new["depth"]) != digest(old["depth"]):
                return False
            new["depth"] = old["depth"]
        return fresh["views"] == cfg["views"]


def sam_matches(folder):
    config = read(folder / "conditions.json")
    run = folder / "sam3d/consensus-seed42"
    rec = read(run / "run.json")
    plan = read(folder / "sam3d/manifest.json")
    scripts = Path(__file__).parent
    return (
        plan["config_sha256"] == digest(folder / "conditions.json")
        and all(
            digest(scripts / name) == h
            for name, h in plan["implementation_sha256"].items()
        )
        and rec["mesh_sha256"] == digest(run / "mesh.glb")
        and rec["mode"] == "consensus"
        and rec["seed"] == 42
        and rec["anchor"] == config["anchor"]
        and [v["id"] for v in rec["views"]] == [v["id"] for v in config["views"]]
        and all(
            digest(row[k]) == view["input_sha256"][k]
            for row, view in zip(config["views"], rec["views"])
            for k in ("rgb", "mask")
        )
    )
