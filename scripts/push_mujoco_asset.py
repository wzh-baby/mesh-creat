"""Apply a finite horizontal hand force at a body-local point and record passive motion."""

import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(args.model.resolve()))
    data = mujoco.MjData(model)
    target = model.body(args.body).id
    direction = np.array(args.direction, dtype=float)
    if not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-8:
        raise ValueError("A finite nonzero horizontal push direction is required")
    direction = np.r_[direction / np.linalg.norm(direction), 0.0]
    local_point = np.array(args.point, dtype=float)
    if args.force <= 0 or args.push_seconds <= 0.4 or args.coast_seconds <= 0:
        raise ValueError("Force and experiment durations must be positive")
    if not np.isfinite(local_point).all():
        raise ValueError("Invalid local application point")
    # Settle on the existing floor with all bearings free.
    for _ in range(round(1.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    origin = data.qpos[:3].copy()
    initial = data.qpos.copy()
    rotation = data.xmat[target].reshape(3, 3).copy()
    world_direction = rotation @ direction
    world_direction[2] = 0
    world_direction /= np.linalg.norm(world_direction)
    elapsed = 0.0
    duration = 1 + args.push_seconds + args.coast_seconds
    fps = 30
    substeps = round(1 / (fps * model.opt.timestep))
    fps = 1 / (substeps * model.opt.timestep)
    camera = mujoco.MjvCamera()
    # A fixed camera and spaced floor marks make displacement visible.
    camera.lookat[:] = [
        origin[0] + 0.9 * world_direction[0],
        origin[1] + 0.9 * world_direction[1],
        0.4,
    ]
    camera.distance = 3.4
    camera.azimuth = (
        np.degrees(np.arctan2(world_direction[1], world_direction[0])) + 100
    )
    camera.elevation = -16
    model.vis.headlight.ambient[:] = 0.55
    model.vis.headlight.diffuse[:] = 0.55
    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 640
    movie = cv2.VideoWriter(
        str(args.output / "push.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (960, 640)
    )
    if not movie.isOpened():
        raise OSError("Could not create push video")
    samples = []
    worst_depth = 0.0
    worst_tilt = 0.0
    maximum_speed = 0.0
    wheel_dofs = []
    swivel_dofs = []
    wheel_body_ids = set()
    for index in range(model.njnt):
        joint = model.joint(index)
        if joint.name.endswith("_roll"):
            wheel_dofs.append(joint.dofadr[0])
            wheel_body_ids.add(model.jnt_bodyid[index])
            swivel = model.joint(joint.name.removesuffix("_roll") + "_swivel")
            swivel_dofs.append(swivel.dofadr[0])
    wheel_contact_dimensions = set()
    settle_duration = 0.5
    quiet_since = None
    release_time = 1.0 + args.push_seconds
    push_end_position = None
    floor = model.geom("floor").id
    hold = 1.0
    peak_force = 0.0
    try:
        with mujoco.Renderer(model, 640, 960) as renderer:
            for frame in range(round(duration * fps)):
                force = np.zeros(3)
                point = np.zeros(3)
                frame_wheel_speed = 0.0
                frame_swivel_speed = 0.0
                for substep in range(substeps):
                    elapsed = frame / fps + (substep + 1) * model.opt.timestep
                    # Smooth force onset and release over 0.2 seconds each.
                    t = elapsed - hold
                    envelope = np.clip(min(t, args.push_seconds - t) / 0.2, 0, 1)
                    force = args.force * envelope * world_direction
                    peak_force = max(peak_force, float(np.linalg.norm(force)))
                    point = (
                        data.xpos[target]
                        + data.xmat[target].reshape(3, 3) @ local_point
                    )
                    data.qfrc_applied[:] = 0
                    mujoco.mj_applyFT(
                        model,
                        data,
                        force,
                        np.zeros(3),
                        point,
                        target,
                        data.qfrc_applied,
                    )
                    mujoco.mj_step(model, data)
                    wheel_speed = float(
                        np.max(np.abs(data.qvel[wheel_dofs]), initial=0.0)
                    )
                    swivel_speed = float(
                        np.max(np.abs(data.qvel[swivel_dofs]), initial=0.0)
                    )
                    frame_wheel_speed = max(frame_wheel_speed, wheel_speed)
                    frame_swivel_speed = max(frame_swivel_speed, swivel_speed)
                    for contact in data.contact:
                        if floor in contact.geom and any(
                            model.geom_bodyid[g] in wheel_body_ids for g in contact.geom
                        ):
                            wheel_contact_dimensions.add(int(contact.dim))
                    worst_depth = max(
                        worst_depth,
                        max(
                            (-c.dist for c in data.contact if floor in c.geom),
                            default=0.0,
                        ),
                    )
                    tilt = np.degrees(
                        np.arccos(
                            np.clip(
                                data.xmat[model.body("base").id].reshape(3, 3)[2, 2],
                                -1,
                                1,
                            )
                        )
                    )
                    worst_tilt = max(worst_tilt, float(tilt))
                    maximum_speed = max(
                        maximum_speed, float(np.linalg.norm(data.qvel[:2]))
                    )
                    if elapsed >= release_time:
                        if push_end_position is None:
                            push_end_position = data.qpos[:3].copy()
                        quiet = (
                            np.linalg.norm(data.qvel[:2]) <= 0.005
                            and np.linalg.norm(data.qvel[3:6]) <= np.deg2rad(2)
                            and swivel_speed <= np.deg2rad(2)
                            and wheel_speed <= np.deg2rad(4)
                        )
                        if not quiet:
                            quiet_since = None
                        elif quiet_since is None:
                            quiet_since = elapsed
                if not np.isfinite(data.qpos).all() or any(
                    w.number for w in data.warning
                ):
                    raise ValueError("Unstable integration during push experiment")
                renderer.update_scene(data, camera)
                scene = renderer.scene
                # Ground lines spaced 0.25 metres are display-only.
                for x in np.arange(-1, 4.01, 0.25):
                    geom = scene.geoms[scene.ngeom]
                    mujoco.mjv_initGeom(
                        geom,
                        mujoco.mjtGeom.mjGEOM_CAPSULE,
                        np.zeros(3),
                        np.zeros(3),
                        np.eye(3).ravel(),
                        np.array([0.35, 0.4, 0.45, 1.0], dtype=np.float32),
                    )
                    a = (
                        origin
                        + x * world_direction
                        + np.array([-world_direction[1], world_direction[0], 0]) * 0.45
                    )
                    b = (
                        origin
                        + x * world_direction
                        - np.array([-world_direction[1], world_direction[0], 0]) * 0.45
                    )
                    a[2] = b[2] = 0.001
                    mujoco.mjv_connector(
                        geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0012, a, b
                    )
                    scene.ngeom += 1
                if np.linalg.norm(force) > 0.1:
                    geom = scene.geoms[scene.ngeom]
                    mujoco.mjv_initGeom(
                        geom,
                        mujoco.mjtGeom.mjGEOM_ARROW,
                        np.zeros(3),
                        np.zeros(3),
                        np.eye(3).ravel(),
                        np.array([0.95, 0.2, 0.08, 1.0], dtype=np.float32),
                    )
                    mujoco.mjv_connector(
                        geom,
                        mujoco.mjtGeom.mjGEOM_ARROW,
                        0.018,
                        point - world_direction * 0.32,
                        point,
                    )
                    scene.ngeom += 1
                rgb = renderer.render()
                image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                phase = (
                    "Settling"
                    if elapsed < hold
                    else (
                        "Push on backrest"
                        if elapsed < hold + args.push_seconds
                        else "Released - passive rolling"
                    )
                )
                if quiet_since is not None and elapsed - quiet_since >= settle_duration:
                    phase = "Base and casters settled"
                travel = float((data.qpos[:3] - origin) @ world_direction)
                speed = float(np.linalg.norm(data.qvel[:2]))
                lines = [
                    phase,
                    f"Force {np.linalg.norm(force):4.1f} N   Time {elapsed:.1f} s",
                    f"Forward {travel:.2f} m   Speed {speed:.2f} m/s",
                    f"Caster swivel max {np.degrees(frame_swivel_speed):.1f} deg/s",
                    "Floor marks 0.25 m",
                ]
                for i, text in enumerate(lines):
                    cv2.putText(
                        image,
                        text,
                        (22, 33 + 27 * i),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (245, 245, 245),
                        1,
                        cv2.LINE_AA,
                    )
                movie.write(image)
                samples.append(
                    dict(
                        time_s=elapsed,
                        forward_m=travel,
                        speed_m_s=speed,
                        force_N=float(np.linalg.norm(force)),
                        height_m=float(data.qpos[2]),
                        max_caster_swivel_deg_s=float(np.degrees(frame_swivel_speed)),
                        max_wheel_roll_deg_s=float(np.degrees(frame_wheel_speed)),
                        base_heading_deg=float(
                            np.degrees(
                                np.arctan2(
                                    data.xmat[model.body("base").id, 3],
                                    data.xmat[model.body("base").id, 0],
                                )
                            )
                        ),
                    )
                )
                if frame in [round(fps * (hold + 0.7)), round(fps * (duration - 0.6))]:
                    cv2.imwrite(str(args.output / f"frame-{frame:04}.jpg"), image)
    finally:
        movie.release()
    final_contact_window = [
        s for s in samples if s["time_s"] > elapsed - settle_duration
    ]
    settled = quiet_since is not None and elapsed - quiet_since >= settle_duration
    joints = {}
    for i in range(model.njnt):
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE:
            q = model.jnt_qposadr[i]
            joints[model.joint(i).name] = float(data.qpos[q] - initial[q])
    forward = float((data.qpos[:3] - origin) @ world_direction)
    moved = forward > 0.05 and worst_tilt < 15 and worst_depth < 0.003
    seat = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "upper_swivel")
    result = dict(
        status="passed" if moved else "failed",
        model=str(args.model.resolve()),
        body=args.body,
        point_body_m=local_point.tolist(),
        direction_world=world_direction.tolist(),
        peak_force_N=peak_force,
        force_duration_s=args.push_seconds,
        force_ramp_seconds=0.2,
        post_release_seconds=args.coast_seconds,
        forward_displacement_m=forward,
        peak_speed_m_s=maximum_speed,
        post_release_displacement_m=float(
            (data.qpos[:3] - push_end_position) @ world_direction
        ),
        max_base_tilt_degrees=worst_tilt,
        max_floor_penetration_m=worst_depth,
        final_speed_m_s=float(np.linalg.norm(data.qvel[:2])),
        wheel_floor_contact_dimensions=sorted(wheel_contact_dimensions),
        base_and_casters_settled=settled,
        settled_after_release_s=quiet_since - release_time if settled else None,
        settle_thresholds={
            "dwell_s": settle_duration,
            "base_linear_speed_m_s": 0.005,
            "base_angular_speed_deg_s": 2,
            "caster_swivel_speed_deg_s": 2,
            "wheel_roll_speed_deg_s": 4,
        },
        final_half_second_peak_caster_swivel_deg_s=max(
            s["max_caster_swivel_deg_s"] for s in final_contact_window
        ),
        final_half_second_peak_wheel_roll_deg_s=max(
            s["max_wheel_roll_deg_s"] for s in final_contact_window
        ),
        final_seat_swivel_deg_s=float(np.degrees(data.qvel[model.jnt_dofadr[seat]]))
        if seat >= 0
        else None,
        joint_changes_rad=joints,
        mass_kg=float(model.body_mass.sum()),
        samples=samples,
    )
    (args.output / "push-report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))
    if not moved:
        raise ValueError("Push did not meet displacement and stability criteria")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--body", default="upper")
    parser.add_argument("--point", type=float, nargs=3, default=[-0.26, 0.026, 0.80])
    parser.add_argument("--direction", type=float, nargs=2, default=[1.0, -0.10])
    parser.add_argument("--force", type=float, default=12.0)
    parser.add_argument("--push-seconds", type=float, default=1.5)
    parser.add_argument("--coast-seconds", type=float, default=3.5)
    run(parser.parse_args())
