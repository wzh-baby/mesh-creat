"""Review calibrated assemblies and replace contaminated atlas regions from real RGB."""

import json
import subprocess
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import trimesh
from articulation_fit import Housing
from articulation_geometry import pose
from articulation_views import EpisodeViews
from fidelity_review import VERDICT, NeedsReview, finish
from observe_articulation import STRING, array, infer, obj
from observed_photo import fixed_observation
from photo_bake import raster
from PIL import Image, ImageDraw
from review_interior_asset import open_scene, pack, read, render
from sam3d_common import digest
from scipy.spatial import cKDTree
from tracking_spec import write_json


def poses_at(plan, evidence, ref, rest):
    poses = {plan["root"]: np.eye(4)}
    unknown = set()
    for joint in plan["joints"]:
        child = joint["child"]
        motion = evidence["parts"][child]
        positions = dict(
            zip(
                motion.get("reference_frames", []),
                motion.get("positions", []),
                strict=True,
            )
        )
        if joint["parent"] in unknown or (
            ref != rest and ref not in positions and joint["type"] != "fixed"
        ):
            unknown.add(child)
        poses[child] = poses[joint["parent"]] @ pose(joint, positions.get(ref, 0))
    return poses, unknown


def project_bounds(housing, camera):
    corners = np.asarray(list(np.ndindex(2, 2, 2))) * housing.size
    return housing.project(camera, corners)


def comparison(directory, label, housing, selected, parts, atlas):
    for mesh in parts.values():
        mesh.visual.material.baseColorTexture = atlas
    paths = []
    for view_id, item in selected.items():
        row, poses, origin, scale = item
        photo = Image.open(row["rgb"]).convert("RGB")
        w, h = size = (640, 416)
        crop = photo.transform(
            size,
            Image.Transform.AFFINE,
            (1 / scale, 0, origin[0], 0, 1 / scale, origin[1]),
            Image.Resampling.BICUBIC,
        )
        posed = {
            name: mesh.copy().apply_transform(poses[name])
            for name, mesh in parts.items()
        }
        model = render(posed, housing, row["camera"], origin, size, scale)
        pair = Image.new("RGB", (w * 2, h + 22), (242, 242, 242))
        pair.paste(crop, (0, 22))
        pair.paste(model, (w, 22))
        caption = ImageDraw.Draw(pair)
        caption.text(
            (8, 4),
            f"{view_id}: actual RGB  {row['camera']} / frame {row['frame']}",
            fill="#161616",
        )
        caption.text(
            (w + 8, 4),
            "Exported mesh, same calibrated camera and observed pose",
            fill="#161616",
        )
        path = directory / f"{label}-{view_id}.jpg"
        pair.save(path, quality=93)
        paths.append(path)
    return paths


def select_views(housing, evidence, plan, obs, masks):
    rest = obs["rest"]
    opened = obs.get("interior_frame", (obs.get("interior_frames") or [rest])[0])
    refs = list(dict.fromkeys([opened, *(obs.get("interior_frames") or []), rest]))[:3]
    by_ref = {ref: [] for ref in refs}
    for row in evidence["frames"]:
        if row["reference_frame"] in by_ref and row["rgb"] in masks:
            by_ref[row["reference_frame"]].append(row)
    # Take complementary camera baselines and states. Keep the fixed RGB-D
    # camera as a cross-check when available.
    selected = {}
    for ref, rows in by_ref.items():
        ranked = sorted(
            rows,
            key=lambda r: (
                -cv2.contourArea(
                    cv2.convexHull(
                        project_bounds(housing, r["camera"]).astype("float32")
                    )
                ),
                r["camera"],
            ),
        )
        if ref == opened:
            ranked = ranked[:3]
        elif ref == rest:
            ranked = ranked[:2]
        else:
            ranked = ranked[:1]
        poses, _ = poses_at(plan, evidence, ref, rest)
        for row in ranked:
            camera = row["camera"]
            xy = project_bounds(housing, camera)
            center = (xy.min(0) + xy.max(0)) / 2
            span = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]) * 640 / 416)
            width = span * 1.55
            origin = center - width / 2 * np.array([1, 416 / 640])
            selected[f"view-{len(selected) + 1}"] = (row, poses, origin, 640 / width)
    return selected


def review_candidate(directory, label, pairs, names, *, retry=False):
    prompt = (
        "Use only these attached images. Do not use tools, commands, or the filesystem. Each attachment shows an actual RGB crop on the LEFT and the textured export on the RIGHT, "
        "in the same calibrated camera and recorded joint state. Review object geometry and appearance. "
        "Ignore the background, hands and unrelated objects. Some moving parts may be hidden or affected "
        "by small motion or calibration offsets. A geometry failure requires a material and reproducible "
        "shape mismatch across distinct observations, not a small silhouette offset, lighting, a hidden "
        "surface, a pose ambiguity or the intended motion range. Identify residual uncertainties in issues. "
        "An appearance failure requires a clear material mismatch (for example baked-in foreground or "
        "the wrong graphic). Distinguish glass reflections that change with viewpoint from contamination. "
        "For localized appearance errors request up to three patches. Include enough margin for feathering "
        "a patch into the surrounding finish. Keep separate materials in separate patches where possible. Use exact "
        f"part IDs from {names}, view IDs shown on the images and a normalized [left,top,right,bottom] "
        "rectangle in the RIGHT 640x416 crop only (exclude header and left half). Choose a source view "
        "showing those same surface points cleanly, preferring a distinct camera/frame. Set uniform_finish "
        "true only for an unprinted, uniform patch wholly within a material boundary; set it false for "
        "glass borders, graphics, and areas crossing two finishes. Use the reference "
        "view as source only if it clearly sees the region and alternate views do not. Do not propose "
        "texture painting or numeric changes to geometry. For a geometry problem provide view IDs that "
        "best constrain the revised fit. Set verdict needs_review for any unresolved material error."
        + (
            " This is a bounded retry. Judge the new render itself and its remaining errors."
            if retry
            else ""
        )
    )
    schema = obj(
        {
            "verdict": VERDICT,
            "geometry": VERDICT,
            "appearance": VERDICT,
            "issues": array(STRING),
            "geometry_views": array(STRING),
            "patches": array(
                obj(
                    {
                        "part": STRING,
                        "region_view": STRING,
                        "source_view": STRING,
                        "rectangle": array({"type": "number"}),
                        "reason": STRING,
                        "uniform_finish": {"type": "boolean"},
                    }
                )
            ),
        }
    )
    # The review is reusable only for the exact image bytes and instructions,
    # with an output that can be traced to a completed tool-free turn.
    try:
        invocation = read(directory / f"{label}.invocation.json")
        events = [
            json.loads(line)
            for line in (directory / f"{label}.events.jsonl").read_text().splitlines()
        ]
        if (
            invocation["images"] == {p.name: digest(p) for p in pairs}
            and (directory / f"{label}.prompt.txt").read_text() == prompt
            and read(directory / f"{label}.schema.json") == schema
            and events[-1]["type"] == "turn.completed"
            and all(
                e.get("item", {}).get("type") in (None, "agent_message", "reasoning")
                for e in events
            )
        ):
            result = read(directory / f"{label}.json")
            message = [
                e["item"]["text"]
                for e in events
                if e.get("item", {}).get("type") == "agent_message"
            ][-1]
            if result == json.loads(message):
                print(f"reuse {label} visual decision", flush=True)
                return result
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return infer(directory, label, pairs, prompt, schema)


def reproject(atlas, parts, housing, selected, patches, masks, evidence, plan, obs):
    """Resample only masked, front-facing, z-buffer-visible texels of a patch."""
    updated = np.asarray(atlas).copy()
    applied = []
    prepared = {}
    bounds = {p["id"]: np.asarray(p["bounds"]) * housing.size for p in obs["parts"]}
    others = {
        key: poses_at(plan, evidence, item[0]["reference_frame"], obs["rest"])[1]
        for key, item in selected.items()
    }

    def observation(key):
        if key not in prepared:
            row, poses, _, _ = selected[key]
            prepared[key] = fixed_observation(
                housing,
                parts,
                row,
                masks[row["rgb"]],
                evidence["owners"],
                poses,
                others[key],
                bounds,
            )
        return prepared[key]

    for patch in patches[:3]:
        name, region, source = (
            patch[key] for key in ("part", "region_view", "source_view")
        )
        rect = np.asarray(patch["rectangle"], dtype=float)
        if (
            name not in parts
            or region not in selected
            or source not in selected
            or rect.shape != (4,)
            or not np.isfinite(rect).all()
            or (rect < 0).any()
            or (rect > 1).any()
            or (rect[2:] <= rect[:2]).any()
            or np.prod(rect[2:] - rect[:2]) > 0.32
        ):
            continue
        ref, ref_poses, origin, scale = selected[region]
        if name in others[region]:
            continue
        mesh = parts[name]
        uv = mesh.visual.uv * [1, -1] + [0, 1]
        xy = uv * (np.array(atlas.size) - 1)
        lo = np.maximum(np.floor(xy.min(0)).astype(int), 0)
        hi = np.minimum(np.ceil(xy.max(0)).astype(int) + 1, atlas.size)
        ids, _, bary = raster(
            xy - lo, np.ones(len(xy)), mesh.faces, tuple((hi - lo)[::-1])
        )
        y, x = np.where(ids >= 0)
        ids = ids[y, x]
        points = np.einsum("ij,ijk->ik", bary[y, x], mesh.triangles[ids])
        projected = housing.project(
            ref["camera"], trimesh.transform_points(points, ref_poses[name])
        )
        xy = (projected - origin) * scale / [640, 416]
        distance = np.minimum(xy - rect[:2], rect[2:] - xy).min(1)
        inside = distance > 0
        if not inside.any():
            continue
        points = points[inside]
        normals = mesh.face_normals[ids[inside]]
        ref_view = observation(region)
        ref_uv, ref_z = ref_view.coords(points, name)
        ix, iy = np.clip(
            np.rint(ref_uv).astype(int), 0, np.array(ref_view.image.shape[1::-1]) - 1
        ).T
        # Front-most points only. Near-boundary texels can be sampled from a
        # different camera where the same surface is away from an occluder.
        visible = (ref_view.owner[iy, ix] == ref_view.names.index(name)) & (
            abs(ref_z - ref_view.depth[iy, ix]) < 0.004
        )
        colors = np.zeros((len(points), 3), "uint8")
        contributing = []
        order = dict.fromkeys(
            [source, *[k for k in selected if k not in (source, region)], region]
        )
        inds = np.flatnonzero(visible)
        reference = copy(ref_view)
        reference.valid = {"*": ref_view.valid["*"]}
        ref_quality, ref_colors, _ = reference.samples(
            points[inds], normals[inds], name
        )
        used = np.zeros(len(inds), bool)
        relaxed = {}
        for key in order:
            if name in others[key]:
                continue
            view = observation(key)
            quality, samples, _ = view.samples(points[inds], normals[inds], name)
            # A different pose may show a different finish near a projected
            # edge. Require agreement with a visible reference color there.
            agree = (ref_quality == 0) | (
                np.max(abs(samples.astype(float) - ref_colors), axis=1) < 40
            )
            valid = (quality > 0) & agree & ~used
            if valid.any():
                colors[inds[valid]] = samples[valid]
                used |= valid
                contributing.append(
                    {
                        "camera": view.camera,
                        "frame": view.frame,
                        "texels": int(valid.sum()),
                    }
                )
            if key == region or view.camera in relaxed:
                continue
            probe = copy(view)
            probe.valid = {"*": view.valid["*"]}
            measured, sampled, _ = probe.samples(points[inds], normals[inds], name)
            relaxed[view.camera] = (measured > 0) & (
                np.max(abs(sampled.astype(float) - ref_colors), axis=1) < 32
            )
        # Exclusion masks still apply. Near a slightly oversized part mask,
        # permit a surface color only when two other calibrated cameras agree
        # with the reference and the ray/depth test admits all three samples.
        support = np.zeros(len(inds), int)
        for camera, valid in relaxed.items():
            if camera != ref_view.camera:
                support += valid
        corroborated = (~used) & (ref_quality > 0) & (support >= 2)
        if corroborated.any():
            colors[inds[corroborated]] = ref_colors[corroborated]
            used |= corroborated
            contributing.append(
                {
                    "camera": ref_view.camera,
                    "frame": ref_view.frame,
                    "texels": int(corroborated.sum()),
                    "corroborated_mask_edges": True,
                }
            )
        usable = np.zeros(len(points), bool)
        usable[inds[used]] = True
        count = int(usable.sum())
        if count < max(80, round(0.12 * int(visible.sum()))):
            continue
        completed = 0
        if patch.get("uniform_finish"):
            # Extend a locally observed flat finish across tiny visibility
            # gaps on the same physical plane. Never extend lettering or
            # paint across a depth or material edge.
            good = np.flatnonzero(usable)
            missing = np.flatnonzero(visible & ~usable)
            if missing.size:
                dist, nearest = cKDTree(points[good]).query(points[missing], k=1)
                neighbor = good[nearest]
                coplanar = (normals[missing] * normals[neighbor]).sum(1) > 0.98
                gap = np.abs(
                    ((points[missing] - points[neighbor]) * normals[neighbor]).sum(1)
                )
                accept = (dist < 0.012) & coplanar & (gap < 0.001)
                colors[missing[accept]] = colors[neighbor[accept]]
                usable[missing[accept]] = True
                completed = int(accept.sum())
        fade = min(0.010, min(rect[2:] - rect[:2]) / 4)
        alpha = np.clip(distance[inside][usable] / fade, 0, 1)[:, None]
        yy, xx = y[inside][usable] + lo[1], x[inside][usable] + lo[0]
        updated[yy, xx] = np.rint(
            updated[yy, xx] * (1 - alpha) + colors[usable] * alpha
        )
        applied.append(
            {
                **patch,
                "texels": count,
                "coplanar_extension_texels": completed,
                "sources": contributing,
            }
        )
    return Image.fromarray(updated), applied


def replace_archive(source, to, patch_files, report, previews):
    """Publish a new package atomically, retaining the verified stage outputs."""
    temp = to.with_suffix(".tmp")
    with ZipFile(source) as baseline, ZipFile(temp, "w") as candidate:
        if set(patch_files) - set(baseline.namelist()):
            raise ValueError("Texture binding differs from the baseline package")
        for entry in baseline.infolist():
            payload = patch_files.get(entry.filename)
            candidate.writestr(
                entry, payload if payload is not None else baseline.read(entry)
            )
        candidate.write(report, "fidelity/fidelity.json")
        for path in previews:
            candidate.write(path, f"fidelity/{path.name}")
    with ZipFile(temp) as candidate:
        if candidate.testzip():
            raise ValueError("Damaged reviewed archive")
    temp.replace(to)


def texture_bindings(root, structure, plan, previous, atlas, output):
    updated = output / "revised-base-color.png"
    atlas.save(updated)
    replacements = {
        str((structure / "base_color.png").relative_to(root)): updated.read_bytes()
    }
    files = [structure / item["visual"] for item in plan["parts"]]
    files += [
        structure / f
        for f in ("structured_surface.glb", "observed_open.glb")
        if (structure / f).is_file()
    ]
    texture = np.asarray(previous)
    for path in files:
        scene = trimesh.load_scene(path, process=False)
        materials = [mesh.visual.material for mesh in scene.geometry.values()]
        for material in materials:
            if not np.array_equal(
                np.asarray(material.baseColorTexture.convert("RGB")),
                texture,
            ):
                raise ValueError("Visual mesh does not use the verified shared atlas")
        for material in materials:
            material.baseColorTexture = atlas
        replacements[str(path.relative_to(root))] = scene.export(file_type="glb")
    for path in (root / "interaction/visual").glob("*.png"):
        if np.array_equal(np.asarray(Image.open(path).convert("RGB")), texture):
            # Preserve the pixel orientation used by the exported OBJ.
            replacements[str(path.relative_to(root))] = updated.read_bytes()
    if len(replacements) == len(files) + 1:
        raise ValueError("No MuJoCo visual atlas matched the baseline")
    return replacements


def run(root, mode):
    structure = root / "structure"
    out = root / "fidelity"
    out.mkdir(exist_ok=True)
    report_file = out / "fidelity.json"
    sweep = read(structure / "motion_sweep.json")
    evidence = read(structure / "motion_evidence.json")
    plan = read(structure / "structure_plan.json")
    interiors = read(structure / "interior_evidence.json")
    textures = read(structure / "texture_manifest.json")["parts"]
    report = {
        "mode": mode,
        "status": "failed",
        "motion_sweep": sweep["status"],
        "housing_registration_rms_px": evidence["housing_registration_rms_px"],
        "joint_heldout_px": {
            name: row["heldout_px"]
            for name, row in evidence["parts"].items()
            if "heldout_px" in row
        },
        "cavity_opening_heldout_px": {
            row["id"]: row.get("surfaces", {}).get("opening", {}).get("heldout_px")
            for row in interiors
        },
        "baseline_photo_area_fraction": {
            name: row["photo_area_fraction"] for name, row in textures.items()
        },
    }
    if sweep["status"] != "passed":
        finish(report_file, report, blocked=True)
    final = None
    pairs = []
    replacements = {}
    if mode == "agent":
        obs = read(root / "observations/observations.json")
        housing = Housing(EpisodeViews(root / "inspect"), obs["corners"])
        masks = {
            row["rgb"]: row["regions"]
            for row in read(structure / "masks/regions.json")["views"]
        }
        selected = select_views(housing, evidence, plan, obs, masks)
        report["views"] = {
            key: {k: row[k] for k in ("camera", "frame", "reference_frame")}
            for key, (row, *_) in selected.items()
        }
        if not selected:
            finish(
                report_file,
                {**report, "error": "No masked calibrated RGB for review"},
                blocked=True,
            )
        parts = open_scene(structure / "structured_surface.glb")
        previous = Image.open(structure / "base_color.png").convert("RGB")
        pairs = comparison(out, "baseline", housing, selected, parts, previous)
        try:
            final = review_candidate(out, "baseline", pairs, list(parts))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            write_json(report_file, {**report, "agent_error": str(exc)})
            raise
        report["baseline_agent"] = final
        atlas = previous
        report["photos_reprojected"] = []
        for turn in (1, 2):
            if final["appearance"] != "needs_review" or not final["patches"]:
                break
            atlas, patches = reproject(
                atlas,
                parts,
                housing,
                selected,
                final["patches"],
                masks,
                evidence,
                plan,
                obs,
            )
            if not patches:
                break
            report["photos_reprojected"].extend(
                {**patch, "attempt": turn} for patch in patches
            )
            label = f"reprojected-{turn}"
            pairs = comparison(out, label, housing, selected, parts, atlas)
            atlas.save(out / "revised-base-color.png")
            try:
                final = review_candidate(out, label, pairs, list(parts), retry=True)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                write_json(report_file, {**report, "agent_error": str(exc)})
                raise
        if (
            report["photos_reprojected"]
            and final["verdict"] == final["geometry"] == final["appearance"] == "pass"
        ):
            replacements = texture_bindings(root, structure, plan, previous, atlas, out)
    finish(
        report_file,
        report,
        final,
        blocked=final is not None
        and (final["geometry"] != "pass" or final["appearance"] != "pass"),
    )
    baseline = root / "review/asset.zip"
    archive = out / "asset.zip"
    if baseline.is_file():
        replace_archive(baseline, archive, replacements, report_file, pairs)
    else:
        with TemporaryDirectory(prefix=".fidelity-baseline-", dir=root) as work:
            temp = Path(work)
            pack(root, temp)
            replace_archive(
                temp / "asset.zip", archive, replacements, report_file, pairs
            )


if __name__ == "__main__":
    import sys

    try:
        run(Path(sys.argv[1]), sys.argv[2])
    except NeedsReview as exc:
        sys.exit(str(exc))
