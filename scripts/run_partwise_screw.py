#!/usr/bin/env python3
"""Run independent part meshes and compile a screw relation asset."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    parts = cfg.get("parts")
    if not isinstance(parts, list) or len(parts) < 2:
        raise ValueError("partwise config needs at least two parts")
    for part in parts:
        if not part.get("name") or not part.get("config"):
            raise ValueError("each part needs name and multiview config")
    if args.plan:
        print(json.dumps({"workflow": "partwise_screw", "parts": parts, "relation": cfg.get("relation", {})}, ensure_ascii=False, indent=2))
        return
    root = Path(__file__).resolve().parent
    python = Path(sys.executable)
    for part in parts:
        config_path = (args.config.parent / part["config"]).resolve()
        subprocess.run(
            [python, str(root / "run_sam3d_multiview.py"), str(config_path), "--mode", "consensus"],
            check=True,
            env=os.environ.copy(),
        )
    builder = root / "build_partwise_screw_asset.py"
    output = (args.config.parent / cfg["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    body = next(p for p in parts if p["name"] == "body")
    pump = next(p for p in parts if p["name"] in {"pump_cap", "cap"})
    body_mesh = Path(json.loads(((args.config.parent / body["config"]).resolve()).read_text())["output"]) / "consensus-seed42" / "mesh.glb"
    pump_mesh = Path(json.loads(((args.config.parent / pump["config"]).resolve()).read_text())["output"]) / "consensus-seed42" / "mesh.glb"
    relation = cfg.get("relation", {})
    subprocess.run(
        [python, str(builder), "--body", str(body_mesh), "--pump", str(pump_mesh), "--output", str(output), "--pitch", str(relation.get("pitch_m", 0.004)), "--turns", str(relation.get("turns", 4.0))],
        check=True,
        env=os.environ.copy(),
    )
    print(output)


if __name__ == "__main__":
    main()
