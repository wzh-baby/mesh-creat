"""Evidence-driven routing, local surface edits, and reusable joint compilation."""

import json
import re
import shutil
from pathlib import Path

import numpy as np
import trimesh
from export_fidelity import photo_sheet, render_export
from fidelity_review import NeedsReview
from hybrid_surface import write_obj
from observe_articulation import STRING, array, infer, obj
from rigid_physics_plan import candidate_bundle, rigid_plan
from structure_operator_dispatch import compile_required_operators
from tracking_spec import write_json

VECTOR = array({"type": "number"})
NUMBER = {"type": "number"}


def enum(*values):
    return {"type": "string", "enum": list(values)}


def read(path):
    return json.loads(path.read_text())


def observe_instance(out, target, frames, forced):
    out.mkdir(parents=True, exist_ok=True)
    if forced:
        write_json(out / "decision.json", {"mode": "rigid", "source": "user", "relations": [], "uncertainties": []})
        return
    rows = target["views"] + target.get("verification_views", [])
    references = out / "target.jpg"
    photo_sheet([(r["rgb"], r["mask"]) for r in rows], references)
    timeline = []
    for camera in sorted({r["camera"] for r in frames}, key=str):
        stream = sorted((r for r in frames if r["camera"] == camera), key=lambda r: r["frame"])
        path = out / f"timeline-{len(timeline)}.jpg"
        photo_sheet([(r["rgb"], None) for r in stream], path)
        timeline.append(path)
    relation = obj({"parent": STRING, "child": STRING,
                    "operator": enum("hinge", "rocker", "knob", "slider", "button", "thread", "caster_swivel", "wheel_roll", "fixed"),
                    "evidence": STRING})
    decision = infer(out, "interaction", [references, *timeline],
        "Use attached images only, no tools. The first sheet identifies ONE target; the remaining "
        "sheets show its recording over time. Track the same instance. Distinguish relative part motion "
        "from camera, hand and whole-object motion. Decide rigid or articulated for the observed task. "
        "Record ambiguous or hidden interactions in uncertainties. A hollow or perforated rigid body is rigid. "
        "Combine supported operators in a parent-first tree rooted at body; use unique ASCII snake_case "
        "child IDs. Cite concrete image/frame observations per joint. Knobs and wheel bearings can be "
        "identified from unambiguous construction; disclose inferred motion. Thread requires evidence of "
        "screw travel; a cap seam alone is insufficient. Unsupported observed motion => needs_review.",
        obj({"mode": enum("rigid", "articulated", "needs_review"), "relations": array(relation),
             "uncertainties": array(STRING)}))
    if decision["mode"] == "rigid" and decision["relations"]:
        decision["mode"] = "needs_review"
    if decision["mode"] == "articulated" and not decision["relations"]:
        decision["mode"] = "needs_review"
    write_json(out / "decision.json", {**decision, "source": "agent"})


def vector(value, *, normalized=False):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or (normalized and ((v < 0) | (v > 1)).any()):
        raise NeedsReview("Invalid three-dimensional landmark")
    return v


def bounds(row):
    lo, hi = (vector(row[key], normalized=True) for key in ("lo", "hi"))
    if (hi <= lo).any():
        raise NeedsReview("Degenerate region in proposed asset coordinates")
    return lo, hi


def export_mesh(mesh, directory):
    mesh.export(directory / "visual.glb")
    material = mesh.visual.material
    image = getattr(material, "baseColorTexture", None)
    if image is None:
        image = getattr(material, "image", None)
    if image is None:
        raise NeedsReview("Textured surface has no base-color image")
    image.save(directory / "visual.png")
    write_obj(directory / "visual.obj", mesh.vertices, mesh.faces, mesh.vertex_normals, mesh.visual.uv, mesh.faces)


def registered_view(row, fit, mesh):
    import cv2
    from photo_bake import View
    to_z = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    if "world_to_camera" in row and "world_from_asset" in fit:
        matrix = np.asarray(row["world_to_camera"]) @ np.asarray(fit["world_from_asset"]) @ to_z
    elif row["id"] == fit.get("anchor_view_id"):
        matrix = np.asarray(fit["camera_from_mesh"]) @ to_z
    else:
        return None
    mask = cv2.imread(row["mask"], 0)
    image = cv2.cvtColor(cv2.imread(row["rgb"]), cv2.COLOR_BGR2RGB)
    view = View(str(row["camera"]), row["frame"], image, np.asarray(row["intrinsics"]), matrix, valid={"*": mask})
    view.prepare({"body": mesh})
    observed, projected = mask > 0, view.owner >= 0
    return view, float(np.count_nonzero(observed & projected) / max(1, np.count_nonzero(observed | projected)))


def refine(source, target, out):
    try:
        _refine_candidate(source, target, out)
    except NeedsReview as exc:
        # An unsafe or unsupported edit is not evidence that the original is adequate.
        # Compare the unmodified metric export against every available camera first.
        baseline = out / "baseline.jpg"
        render_export(source / "visual.glb", baseline)
        photographs = out / "all-observations.jpg"
        rows = target["views"] + target.get("verification_views", [])
        photo_sheet([(r["rgb"], r["mask"]) for r in rows], photographs)
        verdict = infer(out, "baseline_review", [photographs, baseline],
            "Use only the attached images. Do not use tools or read files. Evaluate the ORIGINAL unmodified textured mesh against every attached recorded view. "
            "The proposed edit was not accepted. Decide whether the original already fits the physical "
            "shape, orientation, openings, colors and visible markings to the resolution of the capture. "
            "Reject any visible material mismatch. Record limitations and evidence in your reason.",
            obj({"decision": enum("accept", "reject"), "reason": STRING}))
        if verdict["decision"] != "accept":
            reason = str(exc) + "; baseline: " + verdict["reason"]
            write_json(out / "surface_result.json", {"status": "needs_review", "reason": reason})
            raise NeedsReview(reason) from exc
        for file in source.iterdir():
            if file.is_file():
                shutil.copy2(file, out / file.name)
        write_json(out / "surface_result.json", {"status": "passed", "selected": "original",
                   "rejected_edit": str(exc), "review": verdict})


def _refine_candidate(source, target, out):
    """Bounded local deformation on the measured mesh. Retain UVs and topology."""
    out.mkdir(parents=True, exist_ok=True)
    for f in source.iterdir():
        if f.is_file():
            shutil.copy2(f, out / f.name)
    mesh = trimesh.load(out / "visual.glb", force="mesh", process=False)
    preview = out / "before.jpg"
    render_export(out / "visual.glb", preview)
    photos = out / "fit-photos.jpg"
    rows = target["views"]
    checks = target.get("verification_views", [])
    if not checks and len(rows) >= 2:
        rows, checks = rows[:-1], rows[-1:]
    fit = read(out / "fit.json")
    photo_sheet([(r["rgb"], r["mask"]) for r in rows], photos)
    edits = infer(out, "surface_review", [photos, preview],
        "Only inspect attachments. Compare this SAM3D-derived mesh to recorded views. Identify a "
        "material geometry error separately from texture and occlusion. For localized shape error "
        "give one smooth local deformation: lo,hi in normalized GLB bounding-box XYZ; translation as a fraction of region size, or [0,0,0]; scale factors on "
        "XYZ with 1 unchanged. Front shows X right/Y up; side Z right/Y up; top X right/Z up. "
        "Never hallucinate hidden shape. Return an empty edits array if geometry is supported. "
        "If color, graphics, or background bleed are wrong, set retexture and choose a clear source "
        "from the fitting photo sheet by its 1-based RGB number. Mark pass with no geometry edits for "
        "texture-only corrections. If the shape error cannot be corrected locally choose needs_review.",
        obj({"status": enum("pass", "repair", "needs_review"), "reason": STRING,
             "retexture": {"type": "boolean"}, "photo_number": {"type": "integer"},
             "edits": array(obj({"lo": VECTOR, "hi": VECTOR, "scale": VECTOR, "translation": VECTOR}))}))
    def reject(reason):
        write_json(out / "surface_result.json", {"status": "needs_review", "reason": reason})
        raise NeedsReview(reason)
    if edits["status"] == "needs_review":
        reject(edits["reason"])
    before = mesh.copy()
    if edits["status"] == "pass" and edits["edits"]:
        reject("Surface review both passed and requested deformation")
    if edits["status"] == "repair":
        if len(edits["edits"]) != 1 or not checks:
            reject("A local repair needs a defined region and an independent photographic view")
        region = edits["edits"][0]
        lo, hi = bounds(region)
        factor = vector(region["scale"])
        if (factor < 0.65).any() or (factor > 1.45).any():
            reject("Proposed deformation exceeds local correction bounds")
        translation = vector(region["translation"])
        if np.max(np.abs(translation)) > 0.20:
            reject("Proposed translation exceeds the local region")
        xyz = mesh.vertices.copy()
        size = np.maximum(mesh.extents, 1e-9)
        center = mesh.bounds[0] + (lo + hi) * size / 2
        rel = (xyz - center) / (size * (hi - lo) / 2)
        weight = np.maximum(0, 1 - np.max(abs(rel), axis=1)**2)**2
        if not weight.any():
            reject("Proposed region contains no vertices")
        normals = mesh.face_normals.copy()
        offset = (xyz - center) * (factor - 1) + translation * size * (hi - lo)
        mesh.vertices = xyz + weight[:, None] * offset
        if np.max(np.linalg.norm(mesh.vertices - xyz, axis=1)) <= 1e-6:
            reject("The proposed correction made no measurable change")
        if np.any((np.linalg.norm(normals, axis=1) > 0.5) & ((normals * mesh.face_normals).sum(1) <= 0)):
            reject("Local correction would fold the surface")
        fit["local_surface_correction"] = region
        fit["dimensions_glb_m"] = mesh.extents.tolist()
        fit["dimensions_m"] = mesh.extents[[0, 2, 1]].tolist()
    if edits["retexture"]:
        from bake_asset_photos import bake_geometry
        indices = np.linspace(0, len(rows) - 1, min(6, len(rows)), dtype=int)
        number = edits["photo_number"]
        # Photo-sheet labels identify the original row (not the cropped tile's position).
        if number - 1 not in indices:
            reject("Texture review chose a photograph outside the evidence sheet")
        row = rows[number - 1]
        view = registered_view(row, fit, mesh)
        if view is None or view[1] < 0.80:
            reject("Chosen photograph lacks a reliable registered projection")
        mesh, appearance = bake_geometry("body", mesh, [view[0]], 1024)
        if appearance.get("photo_area_fraction", 0) <= 0:
            reject("The chosen photograph did not contribute surface color")
        fit.update(appearance=appearance, texture_revision=dict(camera=row["camera"], frame=row["frame"]))
    if edits["status"] == "repair" or edits["retexture"]:
        if not checks:
            reject("No independent photographic view for the proposed change")
        scores = []
        for row in checks:
            if row.get("purpose") == "texture_only":
                continue
            initial = registered_view(row, fit, before)
            final = registered_view(row, fit, mesh)
            if initial and final:
                scores.append(dict(frame=row["frame"], camera=row["camera"], before=initial[1], after=final[1]))
        if any(r["after"] + 0.015 < r["before"] for r in scores):
            reject("A registered independent silhouette regressed after the edit")
        fit["revision_silhouettes"] = scores
        export_mesh(mesh, out)
        render_export(out / "visual.glb", out / "after.jpg")
        held = out / "independent-photos.jpg"
        photo_sheet([(r["rgb"], r["mask"]) for r in checks], held)
        verdict = infer(out, "repair_review", [held, preview, out / "after.jpg"],
            "Use attached images only. Compare the before and after meshes against the independent "
            "recording images. Accept only if the proposed correction improves the diagnosed shape or texture error and "
            "preserves the remainder; ambiguity requires rejection.",
            obj({"decision": enum("accept", "reject"), "reason": STRING}))
        if verdict["decision"] != "accept":
            reject(verdict["reason"])
        write_json(out / "fit.json", fit)
    write_json(out / "surface_result.json", {"status": "passed", "review": edits})


def review_part_motion(out, plan, target_photos, timeline):
    """Render the declared kinematic tree so ownership and pivots are visible together."""
    transforms = {plan["root"]: np.eye(4)}
    joints = {j["child"]: j for j in plan["joints"]}
    scene = trimesh.Scene()
    for part in plan["parts"]:
        name = part["name"]
        if name != plan["root"]:
            joint = joints[name]
            pose = np.eye(4)
            kind = joint["type"]
            if kind != "fixed":
                axis = np.asarray(joint["axis"])
                if kind == "screw":
                    travel = min(np.pi / 2, joint["turns"] * 2 * np.pi)
                elif joint.get("continuous"):
                    travel = np.pi / 3
                else:
                    travel = max(joint["limits"], key=abs) * 0.8
                if kind == "prismatic":
                    pose[:3, 3] = travel * axis
                else:
                    pose = trimesh.transformations.rotation_matrix(travel, axis, joint["origin"])
                    if kind == "screw":
                        pose[:3, 3] += axis * travel * joint["pitch_m"] / (2 * np.pi)
            transforms[name] = transforms[joint["parent"]] @ pose
        mesh = trimesh.load(out / part["visual"], force="mesh", process=False)
        scene.add_geometry(mesh, node_name=name, transform=transforms[name])
    path = out / "posed.glb"
    scene.export(path)
    preview = out / "posed.jpg"
    render_export(path, preview)
    answer = infer(out, "partition_review", [target_photos, out / "surface.jpg", preview, *timeline],
        "The first sheet identifies the target, then its rest mesh and an illustrative displaced pose. "
        "The remaining sheets show original motion. Inspect ownership, pivots, parts accidentally "
        "dragged along, and missing exposed surfaces. Judge against observable evidence; the exact "
        "displacement need not match a specific frame. Reject material segmentation or motion errors.",
        obj({"status": enum("pass", "needs_review"), "reason": STRING}))
    if answer["status"] != "pass":
        raise NeedsReview(answer["reason"])


def compile_instance(mesh_file, decision_file, target, out, collision_folder=None, candidate_visual=None):
    out.mkdir(parents=True, exist_ok=True)
    decision = read(decision_file)
    plan = rigid_plan(mesh_file, meters_per_unit=1)
    plan["name"] = target["name"]
    plan["photo_visuals"] = True
    plan_path = out / "structure_plan.json"
    if decision["mode"] == "needs_review":
        raise NeedsReview(f"Unresolved interaction; see {decision_file}")
    if decision["mode"] == "rigid":
        cells = sorted(collision_folder.glob("*.obj")) if collision_folder else []
        if cells:
            plan["parts"][0]["collision_candidates"] = candidate_bundle(candidate_visual, cells)
        write_json(plan_path, plan)
        return
    mesh = trimesh.load(mesh_file, force="mesh", process=False)
    render_export(mesh_file, out / "surface.jpg")
    photo_sheet([(r["rgb"], r["mask"]) for r in target["views"]], out / "photos.jpg")
    packet = infer(out, "joint_landmarks", [out / "surface.jpg", out / "photos.jpg",
                   *sorted(decision_file.parent.glob("timeline-*.jpg"))],
        "Use only the images. Locate each moving part on the reconstructed surface for this "
        "parent-first plan: " + json.dumps(decision["relations"]) +
        ". Root is body. Coordinates normalized to the GLB bounding box. Front X right/Y up, side "
        "Z right/Y up, top X right/Z up. Give child ownership box lo/hi, pivot and unit axis XYZ. "
        "For a thread specify the measured male and female interface radii, pitch and turns. "
        "For other joints give zero thread parameters. Give observed travel limits (rad or metres) "
        "(0 when inapplicable). Actual model extents in metres: " + str(mesh.extents.tolist()) +
        ". Return needs_review for unresolved ownership, axes or required parameters.",
        obj({"status": enum("ready", "needs_review"), "reason": STRING,
             "parts": array(obj({"child": STRING, "lo": VECTOR, "hi": VECTOR, "pivot": VECTOR,
                                 "axis": VECTOR, "limits": VECTOR, "pitch_m": NUMBER, "turns": NUMBER,
                                 "male_radius_m": NUMBER, "female_radius_m": NUMBER}))}))
    if packet["status"] != "ready":
        raise NeedsReview(packet["reason"])
    relations = decision["relations"]
    regions = {r["child"]: r for r in packet["parts"]}
    if not relations or len(regions) != len(relations):
        raise NeedsReview("Incomplete part landmarks")
    owners = np.zeros(len(mesh.faces), int)
    coords = (mesh.triangles_center - mesh.bounds[0]) / np.maximum(mesh.extents, 1e-9)
    names = ["body"]
    ancestors = {"body": [0]}
    joints = []
    for i, rel in enumerate(relations, 1):
        child, parent, op = rel["child"], rel["parent"], rel["operator"]
        if not re.fullmatch("[a-z][a-z0-9_]*", child) or child in names or parent not in names or child not in regions:
            raise NeedsReview("Invalid or disconnected part tree")
        row = regions[child]
        lo, hi = bounds(row)
        inside = ((coords >= lo) & (coords <= hi)).all(1)
        owners[inside & np.isin(owners, ancestors[parent])] = i
        ancestors[child] = [*ancestors[parent], i]
        names.append(child)
        kind = {"slider": "prismatic", "button": "prismatic", "fixed": "fixed", "thread": "screw"}.get(op, "revolute")
        joint = {"name": child + "_joint", "type": kind, "child": child, "parent": parent,
                 "origin": (mesh.bounds[0] + vector(row["pivot"], normalized=True) * mesh.extents).tolist(),
                 "joint_frame": "asset", "operator": op, "evidence": [rel["evidence"]]}
        if kind != "fixed":
            axis = vector(row["axis"])
            if np.linalg.norm(axis) < 1e-8:
                raise NeedsReview("Missing motion axis")
            joint["axis"] = (axis / np.linalg.norm(axis)).tolist()
            if op in ("knob", "wheel_roll", "caster_swivel"):
                joint["continuous"] = True
            elif op == "thread":
                if min(row["pitch_m"], row["turns"], row["male_radius_m"], row["female_radius_m"]) <= 0:
                    raise NeedsReview("Screw travel requires measured pitch and turns")
                joint.update({k: row[k] for k in ("pitch_m", "turns", "male_radius_m", "female_radius_m")})
            else:
                limits = np.asarray(row["limits"])
                if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
                    raise NeedsReview("Invalid observed joint limits")
                joint["limits"] = limits.tolist()
        joints.append(joint)
    plan.update(mode="structure_only", joint_frame="asset", joints=joints, parts=[],
                partition_method="photo_grounded_source_faces")
    for i, name in enumerate(names):
        faces = np.flatnonzero(owners == i)
        if len(faces) < 4:
            raise NeedsReview(f"Insufficient SAM3D surface for part {name}")
        part = mesh.copy()
        part.update_faces(faces)
        part.remove_unreferenced_vertices()
        path = out / (name + ".glb")
        part.export(path)
        plan["parts"].append({"name": name, "visual": path.name, "rest_transform": np.eye(4).tolist()})
    by_child = {j["child"]: j for j in joints}
    features = []
    for rel in relations:
        if rel["operator"] != "wheel_roll":
            continue
        fork = rel["parent"]
        if not any(r["child"] == fork and r["operator"] == "caster_swivel" for r in relations):
            continue
        swivel, roll = by_child[fork], by_child[rel["child"]]
        features.append(dict(kind="caster_assembly", id=fork, base=swivel["parent"], fork=fork,
                             wheel=roll["child"], swivel_axis=swivel["axis"], rolling_axis=roll["axis"],
                             pivot=swivel["origin"], center=roll["origin"]))
        joints.remove(swivel)
        joints.remove(roll)
    if features:
        plan["features"] = features
        from caster_assembly import expand_casters
        try:
            plan = expand_casters(plan)
        except ValueError as exc:
            raise NeedsReview(str(exc)) from exc
        for joint in plan["joints"]:
            joint.setdefault("evidence", by_child[joint["child"]]["evidence"])
            joint["joint_frame"] = "asset"
    review_part_motion(out, plan, out / "photos.jpg", sorted(decision_file.parent.glob("timeline-*.jpg")))
    write_json(plan_path, plan)
    public, _ = compile_required_operators(plan_path)
    if public != plan_path:
        shutil.copyfile(public, plan_path)
