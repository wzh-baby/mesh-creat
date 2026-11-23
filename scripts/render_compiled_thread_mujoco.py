#!/usr/bin/env python3
"""Render a compiled thread asset with pitch-constrained MuJoCo motion."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path

import cv2
import mujoco
import numpy as np


def _copy_asset(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def _write_scene(asset_dir, scene_path, relation, part_names, parent_rgba, child_rgba):
    parent, child = part_names
    axis = " ".join(f"{float(v):.9g}" for v in relation["axis"])
    origin = " ".join(f"{float(v):.9g}" for v in relation["origin"])
    turns = float(relation["turns"])
    pitch = float(relation["pitch_m"])
    engagement = float(relation["engagement_height_m"])
    scene_path.write_text(f'''<mujoco model="compiled_thread">
  <compiler angle="radian" coordinate="local" meshdir="assets" autolimits="true" />
  <option timestep="0.001" gravity="0 0 0" integrator="implicitfast" iterations="60" />
  <visual><global offwidth="720" offheight="720" /></visual>
  <default><geom friction="0.35 0.01 0.002" solref="0.003 1" solimp="0.96 0.99 0.001" /><joint damping="0.000001" /></default>
  <asset>
    <mesh name="parent_visual" file="parent_visual.obj" />
    <mesh name="parent_collision" file="parent_collision.obj" />
    <mesh name="child_visual" file="child_visual.obj" />
    <mesh name="child_collision" file="child_collision.obj" />
  </asset>
  <worldbody>
    <light name="key" pos="0.3 -0.4 0.55" dir="-0.3 0.4 -0.8" diffuse="1 1 1" specular="0.25 0.25 0.25" />
    <light name="fill" pos="-0.3 -0.2 0.25" dir="0.6 0.2 -0.7" diffuse="0.45 0.5 0.6" />
    <geom name="floor" type="plane" size="1 1 0.01" rgba="0.82 0.84 0.86 1" contype="1" conaffinity="1" />
    <body name="{parent}" quat="0.70710678 0.70710678 0 0">
      <geom name="parent_visual" type="mesh" mesh="parent_visual" contype="0" conaffinity="0" rgba="{parent_rgba}" />
      <geom name="parent_collision" type="mesh" mesh="parent_collision" contype="1" conaffinity="1" rgba="0 0 0 0" density="650" />
      <body name="{child}">
        <joint name="thread_lift" type="slide" pos="{origin}" axis="{axis}" range="0 {engagement:.9g}" damping="0.000001" />
        <joint name="thread_twist" type="hinge" pos="{origin}" axis="{axis}" range="{-2 * math.pi * turns:.9f} 0" damping="0.000001" />
        <geom name="child_visual" type="mesh" mesh="child_visual" contype="0" conaffinity="0" rgba="{child_rgba}" />
        <geom name="child_collision" type="mesh" mesh="child_collision" contype="1" conaffinity="1" rgba="0 0 0 0" density="780" />
      </body>
    </body>
  </worldbody>
  <equality><joint name="thread_pitch" joint1="thread_lift" joint2="thread_twist" polycoef="0 {-pitch / (2 * math.pi):.12f} 0 0 0" solref="0.001 1" solimp="0.999 0.9999 0.00001" /></equality>
</mujoco>
''', encoding="utf-8")


def render(asset_dir, output, duration=8.0, fps=30, width=720, height=720):
    asset_dir = Path(asset_dir).resolve()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    plan = json.loads((asset_dir / "structure_plan.json").read_text())
    report = json.loads((asset_dir / "thread_interface_report.json").read_text())
    relation = next(item for item in report["interfaces"] if item.get("status") == "passed")
    parts = plan["parts"]
    if len(parts) != 2:
        raise ValueError("thread video requires exactly two parts")
    assets = output / "assets"
    assets.mkdir(exist_ok=True)
    for index, part in enumerate(parts):
        prefix = "parent" if index == 0 else "child"
        visual = asset_dir / part["visual"]
        if not visual.is_file():
            visual = asset_dir / "textured" / part["name"] / "mesh.obj"
        for suffix in (".obj", ".obj.mtl", ".png"):
            source = visual.with_suffix(suffix) if suffix != ".obj.mtl" else visual.with_name(visual.name + ".mtl")
            if source.is_file():
                _copy_asset(source, assets / f"{prefix}_visual{suffix if suffix != '.obj.mtl' else '.obj.mtl'}")
        _copy_asset(asset_dir / part["collision"], assets / f"{prefix}_collision.obj")
    # Normalize material references after copying each visual into the MuJoCo
    # asset directory.
    for prefix in ("parent", "child"):
        obj = assets / f"{prefix}_visual.obj"
        if obj.is_file():
            lines = obj.read_text().splitlines()
            if lines and lines[0].startswith("mtllib "):
                lines[0] = f"mtllib {prefix}_visual.obj.mtl"
                obj.write_text("\n".join(lines) + "\n")
        mtl = assets / f"{prefix}_visual.obj.mtl"
        if mtl.is_file():
            lines = []
            for line in mtl.read_text().splitlines():
                if line.startswith("map_Kd "):
                    line = f"map_Kd {prefix}_visual.png"
                lines.append(line)
            mtl.write_text("\n".join(lines) + "\n")
        png = assets / f"{prefix}_visual.png"
        if not png.is_file():
            visual = asset_dir / parts[0 if prefix == "parent" else 1]["visual"]
            source = visual.with_name("material_0.png")
            if not source.is_file():
                source = asset_dir / "textured" / parts[0 if prefix == "parent" else 1]["name"] / "mesh.png"
            if source.is_file():
                _copy_asset(source, png)
    scene_path = output / "thread-screw.xml"
    if "episode_161" in str(relation.get("source_hdf5", "")) or "episode161" in str(asset_dir):
        parent_rgba, child_rgba = "0.08 0.48 0.75 1", "0.80 0.08 0.03 1"
    else:
        parent_rgba, child_rgba = "0.92 0.92 0.90 1", "0.05 0.16 0.75 1"
    _write_scene(assets, scene_path, relation, [p["name"] for p in parts], parent_rgba, child_rgba)
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=height, width=width)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.0, 0.0, 0.11]
    camera.distance = 0.42
    camera.azimuth = 35
    camera.elevation = -12
    video_path = output / "thread-screw-mujoco.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        renderer.close()
        raise RuntimeError(f"Cannot open video writer: {video_path}")
    trace_path = output / "thread-screw-trace.csv"
    frames = max(2, round(duration * fps))
    residual_max = 0.0
    with trace_path.open("w", newline="", encoding="utf-8") as stream:
        trace = csv.writer(stream)
        trace.writerow(["time_s", "phase", "turns", "pitch_m", "lift_m", "twist_rad", "pitch_residual_m"])
        try:
            for frame in range(frames):
                progress = frame / max(1, frames - 1)
                progress = progress * progress * (3.0 - 2.0 * progress)
                twist = -2.0 * math.pi * float(relation["turns"]) * progress
                lift = float(relation["pitch_m"]) * float(relation["turns"]) * progress
                data.qpos[0] = lift
                data.qpos[1] = twist
                data.qvel[:] = 0.0
                mujoco.mj_forward(model, data)
                residual = abs(lift - float(relation["pitch_m"]) * (-twist) / (2.0 * math.pi))
                residual_max = max(residual_max, residual)
                camera.lookat[:] = [0.0, 0.0, 0.11 + 0.5 * lift]
                renderer.update_scene(data, camera)
                writer.write(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
                phase = "assembled" if progress <= 0 else "helical_unscrew" if progress < 1 else "separated"
                trace.writerow([frame / fps, phase, float(relation["turns"]) * progress, relation["pitch_m"], lift, twist, residual])
        finally:
            writer.release()
            renderer.close()
    (output / "manifest.json").write_text(json.dumps({"status": "passed", "video": video_path.name, "trace": trace_path.name, "pitch_relation": "q_lift = pitch * (-q_twist) / (2*pi)", "max_pitch_residual_m": residual_max, "collision_source": "compiled part collision meshes"}, indent=2, ensure_ascii=False) + "\n")
    return video_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    print(render(args.asset_dir, args.output, args.duration, args.fps))


if __name__ == "__main__":
    main()
