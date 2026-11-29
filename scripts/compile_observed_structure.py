"""Build a registered structured asset from reviewed or agent-produced observations."""

from collections import defaultdict
import json
from pathlib import Path
import re

import cv2
import numpy as np
import trimesh

from articulation_fit import Housing, axial_motion, select_motion
from articulation_geometry import housing_solid, part_solid, pose, sweep
from observed_photo import texture_scene
from articulation_registration import register
from articulation_views import EpisodeViews
from interior_reconstruction import reconstruct
from structure_operator_dispatch import compile_required_operators
from tracking_spec import write_json


def stationary(housing, frames, rest):
    report = []
    for (cam, ref), row in frames.items():
        if ref == rest:
            continue

        def gray(t):
            return cv2.imread(frames[cam, t]["rgb"], cv2.IMREAD_GRAYSCALE)

        source, target = gray(rest), gray(ref)
        top = (
            np.array([[x, 1, z] for x, z in [(0, 0), (0, 1), (1, 1), (1, 0)]])
            * housing.size
        )
        mask = np.zeros_like(source)
        cv2.fillConvexPoly(
            mask, housing.project(cam, top).round().astype(np.int32), 255
        )
        points = cv2.goodFeaturesToTrack(
            source, 80, 0.009, 6, mask=cv2.erode(mask, np.ones((5, 5), np.uint8))
        )
        if points is None or len(points) < 5:
            raise ValueError(f"Insufficient static housing texture in {cam}")
        track, vis, _ = cv2.calcOpticalFlowPyrLK(source, target, points, None)
        back, ok, _ = cv2.calcOpticalFlowPyrLK(target, source, track, None)
        good = (
            vis.ravel().astype(bool)
            & ok.ravel().astype(bool)
            & (np.linalg.norm(back - points, axis=2).ravel() < 1.0)
        )
        shifts = np.linalg.norm(track[good] - points[good], axis=2)
        if len(shifts) < 5 or np.median(shifts) > 3:
            raise ValueError(
                f"Housing/camera motion requires per-state registration in {cam} at {ref}"
            )
        report.append(
            dict(
                camera=cam,
                reference_frame=ref,
                inliers=len(shifts),
                median_shift_px=float(np.median(shifts)),
            )
        )
    return report


def part_masks(h, obs, parts, frames, motions, owners, out):
    """Prompt each visible component independently, preserving masks in the evidence bundle."""
    import os
    import subprocess
    from articulation_conditions import exclusions

    directory = out / "masks"
    directory.mkdir(exist_ok=True)
    rows, used = [], {}
    for (cam, ref), row in frames.items():
        if ref not in {
            obs["rest"],
            *obs.get("interior_frames", [obs.get("interior_frame", obs["rest"])]),
        }:
            continue
        regions = exclusions(obs, cam, ref, directory)
        image = cv2.imread(row["rgb"], cv2.IMREAD_GRAYSCALE)
        for p in parts:
            geom = part_solid(p, h.size)
            m = motions.get(owners[p["id"]], {})
            if ref in m.get("reference_frames", []):
                q = m["positions"][m["reference_frames"].index(ref)]
                geom.apply_transform(pose(m, q))
            pix = h.project(cam, geom.vertices).round().astype("int32")
            prior = np.zeros_like(image)
            cv2.fillConvexPoly(prior, cv2.convexHull(pix), 255)
            if np.count_nonzero(prior) < 16:
                continue
            prefix = directory / f"{cam}-{ref}-{p['id']}"
            cv2.imwrite(str(prefix.with_suffix(".prior.png")), prior)
            regions.append(
                dict(
                    label=p["id"],
                    shape=p["shape"],
                    prior=str(prefix.with_suffix(".prior.png")),
                    mask=str(prefix.with_suffix(".png")),
                )
            )
        used[cam, ref] = regions
        rows.append(dict(rgb=row["rgb"], regions=regions))
    path = directory / "regions.json"
    write_json(path, dict(views=rows))
    data = os.environ.get(
        "DATA_PYTHON", str(Path(__file__).resolve().parents[1] / ".venv/bin/python")
    )
    subprocess.run(
        [data, str(Path(__file__).with_name("articulation_conditions.py")), str(path)],
        check=True,
    )
    return used


def compile_asset(episode, obs, whole, out):
    out.mkdir(parents=True, exist_ok=True)
    v = EpisodeViews(episode)
    if obs["source_sha256"] != v.audit["sha256"]:
        raise ValueError("Evidence and capture hashes differ")
    h = Housing(v, obs["corners"])
    parts = list(obs["parts"])
    rest = obs["rest"]
    opened = obs.get("interior_frame", (obs.get("interior_frames") or [rest])[0])
    open_refs = obs.get("interior_frames", [opened])
    if not open_refs or opened not in open_refs:
        raise ValueError("Primary interior frame must occur in interior_frames")
    cavities, interiors = [], []
    for spec in obs.get("cavities", []):
        cavity, accessory, report = reconstruct(h, spec, open_refs)
        cavities.append(cavity)
        interiors.append(report)
        if accessory:
            parts.append(accessory)
    write_json(out / "interior_evidence.json", interiors)
    requests = {cam: {rest, *open_refs} for cam in obs["corners"]}
    for p in parts:
        for s in p.get("states", []) + p.get("lines", []):
            for c in set(s["fit"]) | set(s["check"]):
                requests.setdefault(c, {rest}).add(s["ref"])
    frames = v.frames(requests, out / "evidence")
    stability = stationary(h, frames, rest)
    motions, joints = {}, []
    owners = {"body": "body"}
    pieces = defaultdict(list)
    convex = defaultdict(list)
    pieces["body"].append(housing_solid(h.size, parts, cavities, convex["body"]))
    for p in parts:
        name, parent = p["id"], p["parent"]
        if (
            not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name)
            or name in owners
            or parent not in owners
        ):
            raise ValueError(f"Invalid part identity or attachment {name}/{parent}")
        parent_body = owners[parent]
        if (p.get("states") or p.get("lines")) and parent_body != "body":
            raise ValueError(
                "Nested moving parts require observations in a registered moving-parent frame"
            )
        bounds = np.asarray(p["bounds"]) * h.size
        if p.get("states"):
            landmark = h.on_front(obs["primary_camera"], [p["landmark"]], bounds[1, 2])[
                0
            ]
            m = select_motion(h, landmark, bounds, p["states"])
        elif p.get("lines"):
            m = axial_motion(h, bounds, p["lines"], rest)
        else:
            m = dict(
                status="appearance_only",
                reason=p.get("evidence", "No measurable relative motion"),
            )
        if p["shape"] == "dial":
            observed = m
            m = dict(
                type="revolute",
                continuous=True,
                policy="all_knobs_continuous",
                origin=bounds.mean(axis=0).tolist(),
                axis=[0, 0, 1],
                status="prescribed",
                observed_motion=observed,
                positions=observed.get("positions", [])
                if observed["status"] == "verified"
                else [],
                reference_frames=observed.get("reference_frames", [])
                if observed["status"] == "verified"
                else [],
            )
        if p["shape"] == "disc":
            m = dict(
                type="fixed",
                status="attached",
                reference_frames=[],
                positions=[],
                reason=p["evidence"],
            )
        if interiors and p["shape"] == "panel" and m["status"] == "verified":
            missing = set(open_refs) - {rest, *m["reference_frames"]}
            if missing:
                raise ValueError(
                    f"Missing observed {name} pose at open frames {sorted(missing)}"
                )
        motions[name] = m
        if m["status"] in ("verified", "prescribed", "attached"):
            owners[name] = name
            joints.append(
                dict(
                    name=name + "_joint",
                    type=m["type"],
                    parent=parent_body,
                    child=name,
                    **{
                        k: m[k]
                        for k in ("origin", "axis", "limits", "continuous", "policy")
                        if k in m
                    },
                    evidence=[
                        {
                            "report": "motion_evidence.json",
                            "part": name,
                            "reference_frames": m["reference_frames"],
                        }
                    ],
                )
            )
        else:
            owners[name] = parent_body
        pieces[owners[name]].append(part_solid(p, h.size, convex[owners[name]]))
    solids = {
        name: (
            meshes[0]
            if len(meshes) == 1
            else trimesh.boolean.union(meshes, engine="manifold")
        )
        for name, meshes in pieces.items()
    }
    write_json(
        out / "motion_evidence.json",
        dict(
            parts=motions,
            owners=owners,
            housing_size_m=h.size.tolist(),
            housing_registration_rms_px=h.error,
            static_tracks=stability,
            frames=list(frames.values()),
            cavities=cavities,
            source_sha256=obs["source_sha256"],
        ),
    )
    report = sweep(solids, joints)
    write_json(out / "motion_sweep.json", report)
    if report["status"] != "passed":
        raise ValueError(
            f"Intersecting moving solids; inspect {out / 'motion_sweep.json'}"
        )
    _, _, registration = register(whole, h, frames, rest, out)
    masks = part_masks(h, obs, parts, frames, motions, owners, out)
    visuals, area = texture_scene(
        h,
        solids,
        frames,
        rest,
        opened,
        joints,
        motions,
        out,
        masks,
        owners,
        parts,
        open_refs,
        interiors,
    )
    records = []
    scenes = {rest: trimesh.Scene(), opened: trimesh.Scene()}
    for name, mesh in visuals.items():
        path = out / "parts" / name / "visual.glb"
        path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(path)
        hull_paths = []
        for i, hull in enumerate(convex[name]):
            hull_path = path.parent / f"convex-{i:03d}.obj"
            hull.export(hull_path, digits=10)
            hull_paths.append(str(hull_path.relative_to(out)))
        records.append(
            dict(
                name=name,
                visual=str(path.relative_to(out)),
                rest_transform=np.eye(4).tolist(),
                convex_components=hull_paths,
            )
        )
        for ref, scene in scenes.items():
            transform = np.eye(4)
            for joint in joints:
                m = motions[joint["child"]]
                if name == joint["child"] and ref in m["reference_frames"]:
                    transform = pose(
                        joint, m["positions"][m["reference_frames"].index(ref)]
                    )
            scene.add_geometry(
                mesh, node_name=name, geom_name=name, transform=transform
            )
    scenes[rest].export(out / "structured_surface.glb")
    if opened != rest:
        scenes[opened].export(out / "observed_open.glb")
    plan = dict(
        schema_version=1,
        mode="structure_only" if joints else "rigid_mesh",
        name=obs["target_key"],
        base_mode="fixed",
        root="body",
        joint_frame="asset",
        frame=dict(up_axis="+Y", meters_per_unit=1),
        parts=records,
        joints=joints,
        assembled_visual="structured_surface.glb",
        photo_visuals=True,
        whole_source_visual="whole_registered.glb",
        physics_pending=True,
        collision_policy="exact_visual_geometry",
        source_hdf5=v.audit["source"],
        evidence_index="motion_evidence.json",
        open_positions={
            j["name"]: motions[j["child"]]["positions"][
                motions[j["child"]]["reference_frames"].index(opened)
            ]
            for j in joints
            if opened in motions[j["child"]]["reference_frames"]
        },
        geometry_sweep="motion_sweep.json",
        interior_evidence="interior_evidence.json",
    )
    write_json(out / "registration.json", registration)
    write_json(
        out / "texture_manifest.json", dict(base_color="base_color.png", parts=area, registration="photo_registration.json")
    )
    routes = {
        j["name"]: dict(
            operator="slider"
            if j["type"] == "prismatic"
            else (
                "knob"
                if next(p["shape"] for p in parts if p["id"] == j["child"]) == "dial"
                else "hinge"
            ),
            child=j["child"],
            evidence="motion_evidence.json",
            status="passed",
        )
        for j in joints
        if j["type"] != "fixed"
    }
    write_json(
        out / "feature_plan.json",
        dict(
            joint_operators=routes,
            stage="compile_observed_structure",
            motion=motions,
            cavities=cavities,
            sweep=report["status"],
        ),
    )
    write_json(out / "structure_plan.json", plan)
    compile_required_operators(out / "structure_plan.json")
    return plan
