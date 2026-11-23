#!/usr/bin/env python3
"""Simulate and render opening a threaded bottle cap in MuJoCo."""

import argparse
import csv
import json
import math
import shutil
import os
from pathlib import Path

import cv2
import mujoco
import numpy as np


PITCH_M = 0.0028
TURNS = 3.0
CAP_TRAVEL_M = PITCH_M * TURNS
UP_AXIS_QUAT = "0.70710678 0.70710678 0 0"
TORQUE_NM = 0.00014


def write_scene(asset_dir: Path, scene_path: Path, torque_nm: float, pitch_m: float, turns: float) -> None:
    body_rgba = os.environ.get("MUJOCO_BODY_RGBA", "0.32 0.68 0.88 0.82")
    cap_rgba = os.environ.get("MUJOCO_CAP_RGBA", "0.86 0.09 0.045 1")
    scene_path.write_text(
        f'''<mujoco model="bottle_screw">
  <compiler angle="radian" coordinate="local" inertiafromgeom="true" autolimits="true" />
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" iterations="80" />
  <visual><global offwidth="720" offheight="720" /></visual>
  <default>
    <geom friction="0.35 0.01 0.002" solref="0.003 1" solimp="0.96 0.99 0.001" />
    <joint damping="0.000001" armature="0.0000001" />
  </default>
  <asset>
    <mesh name="body_visual" file="assets/bottle_body.obj" />
    <mesh name="body_collision" file="assets/bottle_body_collision.obj" />
    <mesh name="cap_visual" file="assets/bottle_cap.obj" />
    <mesh name="cap_collision" file="assets/bottle_cap_collision.obj" />
  </asset>
  <worldbody>
    <light name="key" pos="0.25 -0.35 0.45" dir="-0.35 0.45 -0.8" diffuse="1 1 1" specular="0.25 0.25 0.25" />
    <light name="fill" pos="-0.3 -0.1 0.25" dir="0.6 0.2 -0.7" diffuse="0.45 0.5 0.6" />
    <geom name="floor" type="plane" size="1 1 0.01" rgba="0.82 0.84 0.86 1" contype="1" conaffinity="1" />
    <body name="bottle" quat="{UP_AXIS_QUAT}">
      <geom name="body_visual" type="mesh" mesh="body_visual" contype="0" conaffinity="0" rgba="{body_rgba}" />
      <geom name="body_collision" type="mesh" mesh="body_collision" density="650" contype="1" conaffinity="1" rgba="0 0 0 0" />
      <body name="cap">
        <joint name="cap_lift" type="slide" pos="0 0.207 0" axis="0 1 0" range="0 0.050000000" damping="0.05" />
        <joint name="cap_twist" type="hinge" pos="0 0.207 0" axis="0 1 0" range="{-2 * math.pi * turns:.9f} 0" damping="0.000001" frictionloss="0.000001" />
        <geom name="cap_rotation_marker" type="box" pos="0.016 0.216 0" size="0.0012 0.0035 0.0012" rgba="0.12 0.75 0.95 1" contype="0" conaffinity="0" />
        <geom name="cap_visual" type="mesh" mesh="cap_visual" contype="0" conaffinity="0" rgba="{cap_rgba}" />
        <geom name="cap_collision" type="mesh" mesh="cap_collision" density="780" contype="1" conaffinity="1" rgba="0 0 0 0" />
      </body>
    </body>
  </worldbody>
  <equality>
    <joint name="thread_pitch" joint1="cap_lift" joint2="cap_twist" polycoef="0 {-pitch_m / (2 * math.pi):.12f} 0 0 0" solref="0.001 1" solimp="0.999 0.9999 0.00001" />
  </equality>
  <actuator>
    <motor name="twist_torque" joint="cap_twist" gear="1" ctrllimited="true" ctrlrange="{-torque_nm:.8f} 0" forcelimited="true" forcerange="{-torque_nm:.8f} 0" />
  </actuator>
</mujoco>
''',
        encoding="utf-8",
    )


def smoothstep(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def render_helical_video(output: Path, duration: float, fps: int, pitch_m: float, turns: float) -> Path:
    """Render a deterministic screw trajectory with MuJoCo geometry and camera.

    The cap pose follows q_lift = -pitch/(2*pi) * q_twist.  This keeps the
    contact path helical for the full engagement and does not apply a separate
    force that could turn the motion into a pull-off.
    """
    asset_dir = output / "assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    for name in ("bottle_body.obj", "bottle_cap.obj", "bottle_body_collision.obj", "bottle_cap_collision.obj"):
        shutil.copyfile(output / name, asset_dir / name)
    scene_path = output / "bottle-screw.xml"
    write_scene(output, scene_path, 0.000001, pitch_m, turns)
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=720)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.0, 0.0, 0.112]
    camera.distance = 0.43
    camera.azimuth = 35
    camera.elevation = -12
    video_path = output / "bottle-screw-helical-mujoco.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (720, 720)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {video_path}")
    trace_path = output / "bottle-screw-helical-trace.csv"
    frame_count = max(2, round(duration * fps))
    start = min(1.0, duration * 0.15)
    stop = max(start + 0.1, duration - min(1.0, duration * 0.15))
    with trace_path.open("w", newline="", encoding="utf-8") as stream:
        trace = csv.writer(stream)
        trace.writerow(["time_s", "phase", "turns", "pitch_m", "qpos_lift_m", "qpos_twist_rad"])
        try:
            for frame in range(frame_count):
                time_s = frame / fps
                progress = smoothstep((time_s - start) / (stop - start))
                q_twist = -2.0 * math.pi * turns * progress
                q_lift = pitch_m * turns * progress
                data.qpos[0] = q_lift
                data.qpos[1] = q_twist
                data.qvel[:] = 0.0
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera)
                pixels = renderer.render()
                writer.write(cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
                phase = "closed" if progress <= 0 else "helical_unscrew" if progress < 1 else "detached"
                trace.writerow([time_s, phase, turns * progress, pitch_m, q_lift, q_twist])
        finally:
            writer.release()
            renderer.close()
    return video_path


def render_video(output: Path, duration: float, fps: int, torque_nm: float, pitch_m: float, turns: float, lift_force_n: float) -> Path:
    asset_dir = output / "assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    for name in ("bottle_body.obj", "bottle_cap.obj", "bottle_body_collision.obj", "bottle_cap_collision.obj"):
        shutil.copyfile(output / name, asset_dir / name)
    scene_path = output / "bottle-screw.xml"
    write_scene(output, scene_path, torque_nm, pitch_m, turns)
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=720)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.0, 0.0, 0.112]
    camera.distance = 0.43
    camera.azimuth = 35
    camera.elevation = -12
    video_path = output / "bottle-screw-mujoco.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (720, 720),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {video_path}")
    trace_path = output / "bottle-screw-trace.csv"
    steps_per_frame = max(1, round(1.0 / (model.opt.timestep * fps)))
    frame_count = round(duration * fps)
    with trace_path.open("w", newline="", encoding="utf-8") as stream:
        trace = csv.writer(stream)
        trace.writerow(["time_s", "phase", "commanded_torque_nm", "lift_force_n", "qpos_lift_m", "qpos_twist_rad"])
        cap_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cap")
        screw_end = -2.0 * math.pi * turns
        detached = False
        try:
            for frame in range(frame_count):
                for _ in range(steps_per_frame):
                    time_s = data.time
                    if not detached and data.qpos[1] <= screw_end + 0.01:
                        detached = True
                        data.eq_active[0] = 0
                    ramp = min(1.0, time_s / 0.35)
                    commanded_torque = 0.0 if detached else -torque_nm * ramp
                    lift_force = 0.0
                    data.ctrl[0] = commanded_torque
                    data.xfrc_applied[cap_body, :] = 0.0
                    if detached:
                        if data.qpos[0] < 0.028:
                            lift_force = lift_force_n
                        else:
                            lift_force = lift_force_n
                        data.xfrc_applied[cap_body, 2] = lift_force
                    mujoco.mj_step(model, data)
                lift_view = max(0.0, float(data.qpos[0] - pitch_m * turns))
                camera.lookat[:] = [0.0, 0.0, 0.112 + 0.8 * lift_view]
                camera.distance = 0.43 + 0.05 * min(1.0, lift_view / 0.04)
                renderer.update_scene(data, camera)
                pixels = renderer.render()
                writer.write(cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
                phase = "lift_off" if detached else "unscrew"
                trace.writerow([data.time, phase, commanded_torque, lift_force, data.qpos[0], data.qpos[1]])
        finally:
            writer.release()
            renderer.close()
    return video_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--torque", type=float, default=TORQUE_NM)
    parser.add_argument("--pitch", type=float, default=PITCH_M)
    parser.add_argument("--turns", type=float, default=TURNS)
    parser.add_argument("--lift-force", type=float, default=0.3)
    parser.add_argument("--helical", action="store_true", help="Render the cap on the screw helix without a lift-off force")
    args = parser.parse_args()
    if args.duration <= 0 or args.fps <= 0 or args.torque <= 0 or args.pitch <= 0 or args.turns <= 0 or args.lift_force <= 0:
        parser.error("duration, fps, torque, pitch, turns, and lift-force must be positive")
    if args.helical:
        path = render_helical_video(args.output.resolve(), args.duration, args.fps, args.pitch, args.turns)
    else:
        path = render_video(args.output.resolve(), args.duration, args.fps, args.torque, args.pitch, args.turns, args.lift_force)
    print(path)


if __name__ == "__main__":
    main()
