"""Apply registered observations to a rigid GLB or the final parts of a structure plan."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import trimesh
from check_camera_frames import camera
from hybrid_surface import rgb_bytes, srgb_to_linear, write_obj, write_ply
from photo_bake import View, bake_part, raster
from photo_views import checked_pose, landmarks, register_frame
from PIL import Image
from tracking_spec import write_json


def source_paint(mesh):
    mat = getattr(mesh.visual, "material", None)
    if hasattr(mat, "to_pbr"):
        mat = mat.to_pbr()
    factor = getattr(mat, "baseColorFactor", None)
    factor = np.full(4, 255) if factor is None else np.asarray(factor)
    im = getattr(mat, "baseColorTexture", None)
    uv = getattr(mesh.visual, "uv", None)
    pixels = (
        np.asarray(im.convert("RGBA")) if im is not None and uv is not None else None
    )
    if pixels is not None and np.any(factor != 255):
        pixels = pixels.copy()
        pixels[:, :, :3] = rgb_bytes(
            srgb_to_linear(pixels[:, :, :3] / 255.0) * (factor[:3] / 255.0)
        )
        pixels[:, :, 3] = np.rint(pixels[:, :, 3] * (factor[3] / 255.0))

    def paint(ids, bary, pts):
        if pixels is not None:
            st = np.einsum("ij,ijk->ik", bary, uv[mesh.faces[ids]])
            st = np.where((st < 0) | (st > 1), st % 1, st)
            x, y = (
                np.rint(
                    st * [pixels.shape[1] - 1, 1 - pixels.shape[0]]
                    + [0, pixels.shape[0] - 1]
                )
                .astype(int)
                .T
            )
            rgba = pixels[y, x].copy()
        elif mesh.visual.kind in ("vertex", "face"):
            rgba = np.uint8(
                np.einsum(
                    "ij,ijk->ik", bary, mesh.visual.vertex_colors[mesh.faces[ids]]
                )
            )
            rgba[:, :3] = rgb_bytes(rgba[:, :3] / 255.0)
        else:
            rgba = np.tile(factor.astype("uint8"), (len(ids), 1))
            rgba[:, :3] = rgb_bytes(rgba[:, :3] / 255.0)
        return rgba, np.full(
            len(ids), pixels is not None or mesh.visual.kind in ("vertex", "face")
        )

    return paint


def render(view, parts):
    colors = np.full(view.image.shape, 224, np.uint8)
    depth = np.full(colors.shape[:2], np.inf)
    for name, g in parts.items():
        xy, z = view.coords(g.vertices, name)
        ids, d, b = raster(xy, z, g.faces, depth.shape)
        use = (ids >= 0) & (d < depth)
        depth[use] = d[use]
        colors[use] = source_paint(g)(ids[use], b[use], None)[0][:, :3]
    return colors, depth


def prediction_anchor(source, rows):
    """Recover the anchor camera from SAM3D's native layout (only its own hashed GLB/RGB)."""
    path = source.parent / "prediction_arrays.npz"
    run = source.parent / "run.json"
    if not path.is_file() or not run.is_file() or source.suffix != ".glb":
        return
    from sam3d_common import digest
    from scipy.spatial.transform import Rotation

    rec = json.loads(run.read_text())
    if rec.get("mesh_sha256") != digest(source):
        return
    anchor = next((r for r in rec.get("views", []) if r["id"] == rec["anchor"]), None)
    if not anchor:
        return
    with np.load(path, allow_pickle=False) as arrays:
        if not {"scale", "rotation", "translation"} <= set(arrays.files):
            return
        s = arrays["scale"].ravel()
        if not np.allclose(s, s[0], rtol=0.005) or s[0] <= 0:
            return
        # Invert the GLB Y-up conversion, then SAM3D's row-vector Rotate
        # transform, then PyTorch3D camera axes to OpenCV camera axes.
        native = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
        axes = np.diag([-1.0, -1, 1])
        rotation = Rotation.from_quat(
            arrays["rotation"].ravel()[[1, 2, 3, 0]]
        ).as_matrix()
        mat = np.eye(4)
        mat[:3, :3] = axes @ rotation.T @ native
        mat[:3, 3] = axes @ arrays["translation"].ravel() / s[0]
    for row in rows:
        if (
            row.get("id") == anchor["id"]
            and Path(row["rgb"]).is_file()
            and digest(row["rgb"]) == anchor.get("input_sha256", {}).get("rgb")
        ):
            row["_layout_seed"] = mat


def refine_layout(image, k, valid, seed, parts):
    """Align the predicted silhouette, then require independent interior photo patches."""
    v = View("layout", 0, image, k, seed)
    rgb, depth = render(v, parts)
    target = valid != 0
    foreground = np.isfinite(depth)
    if min(target.sum(), foreground.sum()) < 100:
        return None

    def axes(mask):
        y, x = np.where(mask)
        xy = np.column_stack((x, y))
        vals, basis = np.linalg.eigh(np.cov(xy.T))
        return xy.mean(0), np.sqrt(vals), basis

    p, a, b = axes(foreground)
    q, c, e = axes(target)
    e *= np.where(np.sum(e * b, axis=0) > 0, 1.0, -1.0)
    affine = e @ np.diag(c / np.maximum(a, 1.0)) @ b.T
    if np.linalg.det(affine) <= 0:
        return None
    warp = np.column_stack((affine, q - affine @ p))
    h, w = depth.shape
    warped = cv2.warpAffine(rgb, warp, (w, h))
    boundary = cv2.warpAffine(foreground.astype("uint8"), warp, (w, h)) != 0
    if (boundary & target).sum() / (boundary | target).sum() < 0.80:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    template = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
    mask = cv2.erode((target & boundary).astype("uint8"), np.ones((11, 11), "uint8"))
    points = cv2.goodFeaturesToTrack(template, 200, 0.007, 7, mask=mask)
    if points is None:
        return None
    inv = cv2.invertAffineTransform(warp)
    world = []
    pixels = []
    for x, y in points[:, 0].round().astype(int):
        if min(x, y, w - 1 - x, h - 1 - y) < 18:
            continue
        patch = template[y - 6 : y + 7, x - 6 : x + 7]
        if patch.std() < 6:
            continue
        score = cv2.matchTemplate(
            gray[y - 16 : y + 17, x - 16 : x + 17], patch, cv2.TM_CCOEFF_NORMED
        )
        _, value, _, peak = cv2.minMaxLoc(score)
        if value < 0.68:
            continue
        # Reject repetitive print and broad edge matches with indistinct peaks.
        xx, yy = peak
        score[max(0, yy - 3) : yy + 4, max(0, xx - 3) : xx + 4] = -1
        if value - score.max() < 0.055:
            continue
        xy = inv[:, :2] @ [x, y] + inv[:, 2]
        i, j = xy.round().astype(int)
        if not (0 <= i < w and 0 <= j < h) or not np.isfinite(depth[j, i]):
            continue
        cam = np.linalg.solve(k, [*xy, 1]) * depth[j, i]
        world.append((cam - seed[:3, 3]) @ seed[:3, :3])
        pixels.append([x + xx - 10, y + yy - 10])
    if len(world) < 12:
        return None
    return checked_pose(np.array(world), np.float32(pixels), k, image.shape[:2])


def references(parts):
    bounds = np.vstack([m.bounds for m in parts.values()])
    mid = (bounds.max(axis=0) + bounds.min(axis=0)) / 2
    dist = np.linalg.norm(np.ptp(bounds, axis=0)) * 1.7
    k = np.array([[490.0, 0, 191.5], [0, 490.0, 191.5], [0, 0, 1]])
    bank = []
    for elev in (0.0, 0.7):
        for a in np.arange(0, 2 * np.pi, np.pi / 2):
            vec = np.array([np.sin(a), elev, np.cos(a)])
            eye = mid + vec * dist
            forward = (mid - eye) / np.linalg.norm(mid - eye)
            right = np.cross(forward, [0, 1, 0])
            right /= np.linalg.norm(right)
            rot = np.stack([right, np.cross(forward, right), forward])
            mat = np.eye(4)
            mat[:3, :3] = rot
            mat[:3, 3] = -rot @ eye
            v = View("reference", 0, np.empty((384, 384, 3), "uint8"), k, mat)
            v.image, v.depth = render(v, parts)
            bank.append(landmarks(v, np.isfinite(v.depth)))
    return bank


def read_observations(rows, parts, inspect):
    bank = None
    views, log = [], []
    calibration = (inspect / "calibration.json") if inspect else None
    calib = (
        json.loads(calibration.read_text())
        if calibration and calibration.is_file()
        else {}
    )

    # Seed the reference bank with the clearest observed target, regardless
    # of frame order. Revisit rejected frames after new real anchors arrive.
    def priority(row):
        if not row.get("mask"):
            return 0.0
        im = cv2.imread(row["rgb"], 0)
        mask = cv2.imread(row["mask"], 0)
        if im is None or mask is None or im.shape != mask.shape:
            return 0.0
        valid = mask > 127
        return (
            np.sqrt(valid.sum()) * np.mean(np.abs(cv2.Laplacian(im, cv2.CV_32F))[valid])
            if valid.any()
            else 0.0
        )

    pending = sorted(
        rows, key=lambda row: ("_layout_seed" in row, priority(row)), reverse=True
    )
    remaining = []

    def candidates():
        for item in pending:
            yield item, True
        if views:
            for item in remaining:
                yield item, False

    for row, first_pass in candidates():
        cam = row.get("camera", row.get("id", "camera"))
        frame = row.get("frame")
        record = {"camera": cam, "frame": frame, "rgb": row["rgb"]}
        log.append(record)
        if (
            not row.get("mask")
            or not Path(row["mask"]).is_file()
            or not Path(row["rgb"]).is_file()
        ):
            record["status"] = "missing_mask_or_image"
            continue
        if "intrinsics" in row:
            k = np.array(row["intrinsics"], float)
            d = np.array(row.get("distortion", []), float)
        elif cam in calib or (cam.endswith("_color") and cam[:-6] in calib):
            k, d, _ = camera(calib, cam)
        else:
            record["status"] = "missing_intrinsics"
            continue
        if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError(f"Invalid camera intrinsics for {cam}")
        im = cv2.imread(row["rgb"])
        if im is None:
            raise ValueError(f"Unreadable observation {row['rgb']}")
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        maps = cv2.initUndistortRectifyMap(k, d, None, k, im.shape[1::-1], cv2.CV_32FC1)
        im = cv2.remap(im, *maps, cv2.INTER_LINEAR)
        valid = np.full(im.shape[:2], 255, "uint8")
        unoccluded = np.ones(im.shape[:2], bool)
        for field in ("mask", "unknown_mask"):
            if row.get(field):
                mask = cv2.imread(row[field], 0)
                if mask is None or mask.shape != valid.shape:
                    raise ValueError(f"Invalid {field} for {cam}")
                mask = cv2.remap(mask, *maps, cv2.INTER_NEAREST)
                valid[(mask < 128) if field == "mask" else (mask >= 128)] = 0
                if field == "unknown_mask":
                    unoccluded &= mask < 128
        silhouette = valid
        valid = cv2.erode(valid, np.ones((3, 3), "uint8"))
        poses = {n: np.asarray(t, float) for n, t in row.get("part_poses", {}).items()}
        matrices = list(poses.values())
        if "camera_from_asset" in row:
            matrices.append(np.asarray(row["camera_from_asset"], float))
        for matrix in matrices:
            if (
                matrix.shape != (4, 4)
                or not np.isfinite(matrix).all()
                or not np.allclose(matrix[3], [0, 0, 0, 1])
                or not np.allclose(
                    matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5
                )
                or np.linalg.det(matrix[:3, :3]) <= 0
            ):
                raise ValueError(
                    "Expected a finite rigid object-to-camera or part transform"
                )
        if set(poses) - parts.keys():
            raise ValueError("Unrecognized part in photograph pose")
        # A supplied pose needs independent landmark checks in the original RGB.
        checks = row.get("check_points", [])
        if "camera_from_asset" in row and len(checks) >= 4:
            mat = np.asarray(row["camera_from_asset"], float)
            xyz = np.array([c["xyz"] for c in checks], float)
            measured = np.array([c["pixel"] for c in checks], float)
            predicted = cv2.projectPoints(
                xyz, cv2.Rodrigues(mat[:3, :3])[0], mat[:3, 3], k, d
            )[0][:, 0]
            err = np.linalg.norm(predicted - measured, axis=1)
            if (
                err.max() > 5
                or np.median(err) > 3
                or np.min(np.ptp(measured, axis=0)) < 12
                or np.linalg.matrix_rank(xyz - xyz.mean(0)) < 2
                or (xyz @ mat[2, :3] + mat[2, 3] <= 0).any()
            ):
                record["status"] = "failed_pose_check"
                continue
            record.update(
                checked_landmarks=len(err), median_check_error_px=float(np.median(err))
            )
        else:
            fit = None
            if "_layout_seed" in row:
                fit = refine_layout(im, k, silhouette, row["_layout_seed"], parts)
                if fit is not None:
                    record["method"] = "sam3d_layout_checked_against_rgb"
            if fit is None:
                if poses:
                    posed = {}
                    for n, g in parts.items():
                        posed[n] = g.copy()
                        posed[n].apply_transform(poses.get(n, np.eye(4)))
                    ref = references(posed)
                else:
                    if bank is None:
                        bank = references(parts)
                    ref = bank
                fit = register_frame(im, k, ref, valid)
            if fit is None:
                record["status"] = "insufficient_pose_evidence"
                if first_pass:
                    remaining.append(row)
                continue
            mat, _, quality = fit
            record.update(quality)
        view = View(cam, frame, im, k, mat, poses, {"*": valid})
        view.prepare(parts)
        target = valid != 0
        known = view.owner >= 0
        # Hand-censored masks may cover only a patch; most evidence must land on the asset.
        alignment = np.count_nonzero(target & known) / max(1, np.count_nonzero(target))
        precision = np.count_nonzero(target & known) / max(
            1, np.count_nonzero(known & unoccluded)
        )
        record["visible_mask_precision"] = float(precision)
        if alignment < 0.73 or precision < 0.60:
            record.update(status="failed_mask_alignment", mask_overlap=alignment)
            continue
        record.update(
            status="verified", mask_overlap=alignment, camera_from_asset=mat.tolist()
        )
        views.append(view)
        if not poses:
            if bank is None:
                bank = []
            bank.append(landmarks(view, known & target))
    # Keep the final decision for each (camera, frame, file), including retries.
    return views, list({(r["camera"], r["frame"], r["rgb"]): r for r in log}.values())


def bake_geometry(name, g, views, resolution, *, fallback=None):
    mat = getattr(g.visual, "material", None)
    if hasattr(mat, "to_pbr"):
        mat = mat.to_pbr()
    # Independently mapped PBR channels must retain their original UVs.
    if any(
        getattr(mat, k, None) is not None
        for k in (
            "normalTexture",
            "emissiveTexture",
            "occlusionTexture",
            "metallicRoughnessTexture",
        )
    ):
        return g, {
            "photo_area_fraction": 0.0,
            "source_area_fraction": 1.0,
            "completion_area_fraction": 0.0,
            "reason": "retain_multichannel_material",
        }
    paint = fallback if fallback is not None else source_paint(g)
    uv, im, report, _, _, _, tiny = bake_part(
        name, g, views, resolution, paint, preserve_inferred_fallback=fallback is not None
    )
    # Very thin faces can fall between UV texel centers. Preserve their original
    # sampling exactly where an atlas has no evidence (grip ridges, decal backs).
    if tiny.any() and report["photo_area_fraction"]:
        original = getattr(mat, "baseColorTexture", None)
        src_uv = getattr(g.visual, "uv", None)
        if (
            original is not None
            and src_uv is not None
            and np.all((src_uv >= 0) & (src_uv <= 1))
        ):
            fallback = original.convert("RGBA")
            factor = getattr(mat, "baseColorFactor", None)
            if factor is not None and np.any(factor != 255):
                raw = np.array(fallback)
                raw[:, :, :3] = rgb_bytes(
                    srgb_to_linear(raw[:, :, :3] / 255.0)
                    * (np.asarray(factor[:3]) / 255.0)
                )
                raw[:, :, 3] = np.rint(raw[:, :, 3] * (float(factor[3]) / 255.0))
                fallback = Image.fromarray(raw)
            small_uv = src_uv[g.faces[tiny]]
            extra = report["subpixel_area_fraction"]
            report["source_area_fraction"] += extra
            report["completion_area_fraction"] = max(
                0, report["completion_area_fraction"] - extra
            )
        else:
            ids = np.flatnonzero(tiny)
            colors, _ = paint(ids, np.full((len(ids), 3), 1 / 3), None)
            w = max(1, min(resolution, len(ids)))
            raw = np.zeros(((len(ids) + w - 1) // w, w, 4), "uint8")
            raw.reshape(-1, 4)[: len(ids)] = colors
            fallback = Image.fromarray(raw)
            ii = np.arange(len(ids))
            xy = np.column_stack(
                ((ii % w + 0.5) / w, 1 - (ii // w + 0.5) / raw.shape[0])
            )
            small_uv = np.repeat(xy[:, None], 3, axis=1)
        sheet = Image.new(
            "RGBA", (max(im.width, fallback.width), im.height + fallback.height + 4)
        )
        sheet.paste(im, (0, 0))
        sheet.paste(fallback, (0, im.height + 4))
        uv[:, :, 0] *= im.width / sheet.width
        uv[:, :, 1] = (uv[:, :, 1] * im.height + fallback.height + 4) / sheet.height
        uv[tiny] = small_uv * [
            fallback.width / sheet.width,
            fallback.height / sheet.height,
        ]
        im = sheet
    if not report["photo_area_fraction"]:
        return g, report
    if mat is None:
        mat = trimesh.visual.material.PBRMaterial(metallicFactor=0, roughnessFactor=0.7)
    else:
        mat = mat.copy()
    mat.baseColorFactor = [255, 255, 255, 255]
    mat.baseColorTexture = im
    # glTF indexes position, normal and UV together. Split vertices only at seams.
    _, first, inverse = np.unique(
        np.column_stack((g.faces.ravel(), uv.reshape(-1, 2))),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    vi = g.faces.ravel()[first]
    mesh = trimesh.Trimesh(
        g.vertices[vi],
        inverse.reshape(-1, 3),
        vertex_normals=g.vertex_normals[vi],
        visual=trimesh.visual.TextureVisuals(uv=uv.reshape(-1, 2)[first], material=mat),
        metadata=g.metadata.copy(),
        process=False,
    )
    return mesh, report


def _bake_asset(source, config, output, inspect, structure_edits):
    settings = json.loads(config.read_text())
    rows = settings.get("appearance", {}).get("views")
    if rows is None:
        rows = list(settings.get("views", []))
        for group in settings.get("view_candidates", []):
            rows.extend({"camera": group["id"], **row} for row in group["candidates"])
    for row in rows:
        for key in ("rgb", "mask", "unknown_mask"):
            if row.get(key):
                row[key] = str((config.parent / row[key]).resolve())
    prediction_anchor(source, rows)
    structured = source.suffix == ".json"
    plan = json.loads(source.read_text()) if structured else {}
    source_root = source.parent
    records = {p["name"]: p for p in plan.get("parts", [])}
    scene = trimesh.Scene() if structured else trimesh.load_scene(source, process=False)
    if structured:
        for n, p in records.items():
            g = trimesh.load(source_root / p["visual"], force="mesh", process=False)
            scene.add_geometry(
                g, geom_name=n, node_name=n, transform=p["rest_transform"]
            )
    parts = {}
    for n in scene.graph.nodes_geometry:
        t, key = scene.graph[n]
        g = scene.geometry[key].copy()
        g.apply_transform(t)
        parts[n] = g
    views, log = read_observations(rows, parts, inspect)
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    for index, (n, g) in enumerate(parts.items()):
        prior_paint = source_paint(g)
        has_source = bool(
            prior_paint(np.array([0]), np.array([[1.0, 0.0, 0.0]]), None)[1][0]
        )
        report[n] = {
            "photo_area_fraction": 0.0,
            "source_area_fraction": float(has_source),
            "completion_area_fraction": float(not has_source),
            "views": [],
        }
        mesh = g
        if views:
            mesh, report[n] = bake_geometry(n, g, views, 1024)
        material = getattr(mesh.visual, "material", None)
        if hasattr(material, "to_pbr"):
            material = material.to_pbr()
        im = getattr(material, "baseColorTexture", None)
        if im is not None:
            filename = f"texture-{index:03d}.png"
            im.save(output / filename)
            report[n]["base_color"] = filename
        if not report[n]["photo_area_fraction"]:
            continue
        t, key = scene.graph[n]
        mesh.apply_transform(np.linalg.inv(t))
        # Instanced source meshes may need distinct observations at each node.
        if sum(scene.graph[x][1] == key for x in parts) > 1:
            parent = scene.graph.transforms.parents[n]
            edge = dict(scene.graph.transforms.edge_data[parent, n])
            edge.pop("geometry", None)
            key = trimesh.util.unique_name(n, scene.geometry)
            scene.graph.update(frame_to=n, frame_from=parent, geometry=key, **edge)
        scene.geometry[key] = mesh
        if structured:
            p = records[n]
            original = (source_root / p["visual"]).resolve()
            try:
                rel = original.relative_to(source_root)
            except ValueError:
                rel = Path("parts") / f"photo-{index:03d}" / ("mesh" + original.suffix)
            p["visual"] = str(rel)
            path = structure_edits / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            if "collision_reference" not in p and not p.get("convex_components"):
                reference = path.with_name(path.stem + ".pre-bake" + path.suffix)
                shutil.copyfile(original, reference)
                p["collision_reference"] = str(reference.relative_to(structure_edits))
            if path.suffix == ".obj":
                write_obj(
                    path,
                    mesh.vertices,
                    mesh.faces,
                    mesh.vertex_normals,
                    mesh.visual.uv,
                    mesh.faces,
                )
                im.save(path.with_suffix(".png"))
                if original.with_suffix(".ply").exists():
                    rgba = mesh.visual.to_color().vertex_colors
                    write_ply(
                        path.with_suffix(".ply"),
                        mesh.vertices,
                        mesh.faces,
                        rgba,
                        mesh.visual.uv[mesh.faces],
                    )
                p["texture"] = str(
                    path.with_suffix(".png").relative_to(structure_edits)
                )
                p["texture_size"] = list(im.size)
            elif path.suffix == ".glb":
                mesh.export(path)
            else:
                raise ValueError(f"Unsupported part visual {path}")
    changed = any(p["photo_area_fraction"] > 0 for p in report.values())
    manifest = {
        "status": "passed",
        "mode": "registered_rgb" if changed else "source_preserved",
        "parts": report,
        "registration": log,
    }
    if structured:
        plan["photo_visuals"] = True
        if changed:
            scene.export(structure_edits / plan["assembled_visual"])
            plan["appearance_quality"] = {
                "status": "registered_rgb",
                "raw_rgb_projection": True,
            }
        write_json(structure_edits / source.name, plan)
        manifest_path = source_root / plan.get(
            "texture_manifest", "texture_manifest.json"
        )
        existing = (
            json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        )
        existing["photo_bake"] = dict(
            manifest,
            parts={
                n: dict(
                    row, base_color=records[n].get("texture") or records[n]["visual"]
                )
                for n, row in report.items()
            },
        )
        if isinstance(existing.get("parts"), list):
            for part in existing["parts"]:
                if (
                    part["name"] in records
                    and report[part["name"]]["photo_area_fraction"]
                ):
                    part["texture_size"] = records[part["name"]].get("texture_size")
        write_json(structure_edits / manifest_path.relative_to(source_root), existing)
    elif changed:
        scene.export(output / source.name)
    else:
        shutil.copyfile(source, output / source.name)
    write_json(output / "texture_manifest.json", manifest)
    return manifest


def bake_asset(source, config, output, inspect=None):
    """Prepare every visual first. Roll back the group if publication fails."""
    source, output = source.resolve(), output.resolve()
    if output == source.parent:
        raise ValueError("Appearance output must be separate from its input")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".photo-") as temp:
        stage = Path(temp)
        edits = stage / "structure"
        edits.mkdir()
        files = stage / "appearance"
        result = _bake_asset(source, config, files, inspect, edits)
        backups = []
        try:
            for folder, dest in [(files, output), (edits, source.parent)]:
                for item in sorted(folder.rglob("*")):
                    if not item.is_file():
                        continue
                    target = dest / item.relative_to(folder)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    backup = None
                    if target.exists():
                        backup = stage / f"backup-{len(backups)}"
                        os.link(target, backup)
                    item.replace(target)
                    backups.append((target, backup))
        except BaseException:
            for target, backup in reversed(backups):
                if backup is None:
                    target.unlink()
                else:
                    backup.replace(target)
            raise
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inspect", type=Path)
    args = parser.parse_args()
    bake_asset(args.source, args.config, args.output, args.inspect)
