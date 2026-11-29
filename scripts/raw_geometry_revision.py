"""Apply reviewed metric dimensions to an RGB-D rigid surface and retain its UVs."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import raw_metric_asset
import trimesh
from hybrid_surface import write_obj
from tracking_spec import write_json


def run(config, revision):
    dimensions = revision["dimensions_m"]
    raw_metric_asset.run(config)
    metric = config.parent / "metric"
    report_path = metric / "fit.json"
    report = json.loads(report_path.read_text())
    visual_path = metric / "visual.glb"
    mesh = trimesh.load(visual_path, force="mesh", process=False)
    z_up = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    mesh.apply_transform(z_up)
    original = mesh.extents.copy()
    if not np.isfinite(original).all() or np.any(original <= 0):
        raise ValueError("Visual surface has no valid 3D dimensions")
    target = np.array(
        [
            old if new is None else new
            for old, new in zip(original, dimensions, strict=True)
        ]
    )
    factors = target / original
    mesh.apply_scale(factors)
    for path in (config.parent / "functional-collision").glob("*.obj"):
        cell = trimesh.load(path, force="mesh")
        cell.apply_transform(z_up)
        cell.apply_scale(factors)
        cell.apply_transform(z_up.T)
        cell.export(path, digits=12)

    perforations = config.parent / "perforations.json"
    if perforations.exists():
        sheet = json.loads(perforations.read_text())
        sheet["outline"] = (np.asarray(sheet["outline"]) * factors[:2]).tolist()
        for key in ("holes", "lower_holes"):
            holes = np.asarray(sheet.get(key, []))
            if len(holes):
                holes[:, :2] *= factors[:2]
                # Existing insertion checks use an inscribed circular clearance.
                sheet[key + "_radii_xy"] = (holes[:, 2:3] * factors[:2]).tolist()
                holes[:, 2] *= min(factors[:2])
                sheet[key] = holes.tolist()
        for key in ("top_z", "base_z", "thickness_m"):
            sheet[key] *= factors[2]
        write_json(perforations, sheet)

    view_config = json.loads(config.read_text())
    anchor = next(
        row for row in view_config["views"] if row["id"] == view_config["anchor"]
    )
    mask = cv2.imread(anchor["mask"], 0) > 0
    # The photos establish proportions without providing camera calibration.
    # Keep the RGB-D pose and report the effect of the revision in its anchor.
    report["pre_revision_anchor_silhouette_iou"] = report["anchor_silhouette_iou"]
    report["anchor_silhouette_iou"] = raw_metric_asset.projected_iou(
        mesh, anchor, np.asarray(report["camera_from_mesh"]), mask
    )
    report["operator"] += "+reviewed_dimensions"
    report["dimension_revision"] = {
        "body_axes": "X, Y, Z in meters, Z up",
        "original_dimensions_m": original.tolist(),
        "corrected_dimensions_m": mesh.extents.tolist(),
        "axis_scale": factors.tolist(),
        "reference": revision.get("reference"),
    }
    mesh.apply_transform(z_up.T)
    mesh.export(visual_path)
    write_obj(
        metric / "visual.obj",
        mesh.vertices,
        mesh.faces,
        mesh.vertex_normals,
        mesh.visual.uv,
        mesh.faces,
    )
    write_json(report_path, report)


if __name__ == "__main__":
    run(Path(sys.argv[1]), json.loads(sys.argv[2]))
