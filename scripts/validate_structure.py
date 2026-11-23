"""Fail-closed evidence and exported-part checks, separate from hinge/IoU checks."""

import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from observe_articulation import digest, validate_inventory


def load_structure(path):
    path = Path(path)
    report = json.loads(path.read_text())
    if report.get("status") != "ready" or report.get("schema_version") != 1:
        raise ValueError("Structure observation is not ready")
    validate_inventory(
        report["inventory"], report["crops"], profile=report.get("profile", "cabinet")
    )
    # A packet is portable only as a complete directory, and is hash-bound to RGB.
    for relative, expected in [(report["image"], report["image_sha256"])] + [
        (c["crop"], c["crop_sha256"]) for c in report["crops"]
    ]:
        file = (path.parent / relative).resolve()
        if not file.is_relative_to(path.parent.resolve()) or digest(file) != expected:
            raise ValueError(f"Structure image hash/path mismatch: {relative}")
    held = report["held_out_timestamps"]
    for crop in report["crops"]:
        if any(
            abs(crop["timestamp_raw"] - t) <= report["held_out_guard_raw"] for t in held
        ):
            raise ValueError("Structure packet contains held-out evidence")
    return report


def author_guidance(report):
    if report.get("profile") == "teapot":
        return (
            "MULTI-VIEW TEAPOT STRUCTURE CONTRACT. The attached collage shows the same "
            "teapot across time and viewpoints. Use the SAM3D exterior and corroborated "
            "RGB observations to reconstruct its proportions, seated lid, spout and bail. "
            "Preserve the source blue-and-white appearance where feasible. Use one "
            "revolute joint named handle_hinge through the paired bail mounts. Keep the "
            "seated lid with the fixed vessel unless separate movement is visible. "
            "Place fixed components on the body link and moving components on the handle "
            "link. Every observed component must have both visual and collision geometry "
            "named by its inventory id or id__subpart. Use collision pieces along the bail "
            "that leave its opening clear. Identify estimated joint limits, interior, "
            "mass, inertia and surface parameters as assumptions. Inventory: "
            + json.dumps(report["inventory"], ensure_ascii=False)
        )
    return (
        "MANDATORY MULTI-VIEW STRUCTURE CONTRACT. The attached image is a labeled "
        "collage of the SAME object at different cameras and door states, not multiple "
        "objects. The source SAM3D mesh is only an exterior scaffold: its missing/filled "
        "interior must not override open-door RGB evidence. RGB evidence also governs "
        "surface feature placement and topology: scaffold bumps are not proof of a real "
        "part. Compare recesses versus protrusions, rounded versus sharp boundaries, "
        "and each feature's position relative to the door, cavity and body edges across "
        "views. Model these shapes explicitly rather than using colored flat boxes. "
        "Author the canonical closed "
        "pose with a usable cavity and one articulated door. Reconcile the inventory with "
        "ALL image panels BEFORE writing geometry. For EVERY observed inventory component, "
        "create SDK visuals named by its exact id (or id__subpart for a composite) on the link named "
        "by attachment (carcass or door), using physically meaningful nonzero geometry "
        "and collidable=True. The exported URDF must contain BOTH visual and collision "
        "with that name/prefix and attachment (SDK __component_NNN splits are supported). "
        "Use separate panel/rail collision primitives for hollow shells and baskets; do not "
        "use a single convex collision hull that fills a cavity. Do not hide missing structure with material "
        "colors, a solid cavity box, dummy/tiny shapes or a renamed unrelated panel. "
        "Fixed dividers belong to carcass; door pockets/liner move with door. Unknown "
        "regions remain assumptions, not observed absence. Record tentative geometry, "
        "uncalibrated scale/thickness/depth and physics priors as assumptions. Do not use "
        "reference meshes. Inventory (model-inferred RGB evidence, not measured truth): "
        + json.dumps(report["inventory"], ensure_ascii=False)
    )


def copy_evidence(path, destination):
    """Copy the portable evidence packet, never a parent directory or unrelated assets."""
    path, destination = Path(path), Path(destination)
    packet = load_structure(path)
    destination.mkdir()
    shutil.copy2(path, destination / "structure.json")
    required = {packet["image"], *(c["crop"] for c in packet["crops"])}
    optional = {"frames.json", "crops.json", "inventory_review.json"}
    for name in ("survey", "inventory"):
        optional.update(
            name + suffix
            for suffix in (
                ".json",
                ".schema.json",
                ".prompt.txt",
                ".invocation.json",
                ".events.jsonl",
            )
        )
    for relative in required | optional:
        source = path.parent / relative
        if source.is_file():
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


def geometry_valid(element, root):
    geometry = element.find("geometry")
    if geometry is None or len(geometry) != 1:
        return False
    shape = geometry[0]
    keys = {
        "box": ("size",),
        "sphere": ("radius",),
        "cylinder": ("radius", "length"),
        "mesh": ("scale",),
    }
    if shape.tag not in keys:
        return False
    try:
        values = [
            float(v)
            for key in keys[shape.tag]
            for v in shape.get(key, "1 1 1" if shape.tag == "mesh" else "").split()
        ]
    except ValueError:
        return False
    expected = {"box": 3, "sphere": 1, "cylinder": 2, "mesh": 3}[shape.tag]
    if len(values) != expected or not all(math.isfinite(v) and v > 0 for v in values):
        return False
    if shape.tag == "mesh":
        mesh = root / shape.get("filename", "")
        return mesh.is_file() and mesh.stat().st_size > 0
    return True


def validate_structure(urdf, observation):
    urdf = Path(urdf)
    robot = ET.parse(urdf).getroot()
    errors, checked = [], []
    for part in observation["inventory"]["parts"]:
        if part["certainty"] != "observed":
            continue
        link = robot.find(f"./link[@name='{part['attachment']}']")
        item = {
            "id": part["id"],
            "attachment": part["attachment"],
            "evidence_frames": [e["frame_id"] for e in part["evidence"]],
        }
        for tag in ("visual", "collision"):
            matches = (
                []
                if link is None
                else [
                    g
                    for g in link.findall(tag)
                    if g.get("name") == part["id"]
                    or g.get("name", "").startswith(part["id"] + "__")
                ]
            )
            valid = (
                bool(matches)
                # URDF permits repeated labels (e.g. grille ribs). Reject
                # duplicated elements, not legitimate distinct placements.
                and len({ET.tostring(g) for g in matches}) == len(matches)
                and all(geometry_valid(g, urdf.parent) for g in matches)
            )
            item[tag] = valid
            item[tag + "_elements"] = [g.get("name") for g in matches]
            if not valid:
                errors.append(
                    f"{part['attachment']}/{part['id']}: missing/invalid {tag}"
                )
        checked.append(item)
    if not checked:
        errors.append("No corroborated physical components to validate")
    return {
        "ok": not errors,
        "errors": errors,
        "components": checked,
        "tentative_parts": [
            p["id"]
            for p in observation["inventory"]["parts"]
            if p["certainty"] == "tentative"
        ],
        "unobserved_regions": observation["inventory"]["unobserved_regions"],
        "scope": "Evidence coverage and named geometry/attachment checks, not metric fidelity",
        "real_data_accuracy_validated": False,
    }
