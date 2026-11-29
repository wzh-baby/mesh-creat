#!/usr/bin/env python3
"""Observe an episode before authoring: timeline survey -> crops -> part inventory.

Only raw RGB evidence is given to the vision model. No reference mesh, previous
reconstruction or manually supplied part count is used. This is semantic visual
inference, not calibrated multi-view triangulation or physical identification.
"""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

from codex_worker import sandbox_mode


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def obj(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def array(item):
    return {"type": "array", "items": item}


STRING = {"type": "string"}
BOX = array({"type": "number"})
STATE = {"type": "string", "enum": ["closed", "partial", "open", "unknown"]}
SURVEY_SCHEMA = obj(
    {
        "selections": array(
            obj(
                {"frame_id": STRING, "bbox": BOX, "door_state": STATE, "reason": STRING}
            )
        ),
        "limitations": array(STRING),
    }
)
TEAPOT_SURVEY_SCHEMA = obj(
    {
        "selections": array(
            obj(
                {
                    "frame_id": STRING,
                    "bbox": BOX,
                    "handle_state": STATE,
                    "reason": STRING,
                }
            )
        ),
        "limitations": array(STRING),
    }
)
INVENTORY_SCHEMA = obj(
    {
        "views": array(
            obj(
                {
                    "frame_id": STRING,
                    "door_state": STATE,
                    "interior_visible": {"type": "boolean"},
                }
            )
        ),
        "parts": array(
            obj(
                {
                    "id": STRING,
                    "description": STRING,
                    "attachment": {"type": "string", "enum": ["carcass", "door"]},
                    "certainty": {"type": "string", "enum": ["observed", "tentative"]},
                    "geometry_description": STRING,
                    "evidence": array(
                        obj({"frame_id": STRING, "bbox": BOX, "observation": STRING})
                    ),
                    "dimension_assumptions": STRING,
                }
            )
        ),
        "unobserved_regions": array(STRING),
        "conflicts": array(STRING),
    }
)


TEAPOT_INVENTORY_SCHEMA = obj(
    {
        **INVENTORY_SCHEMA["properties"],
        "views": array(
            obj(
                {
                    "frame_id": STRING,
                    "handle_state": STATE,
                    "interior_visible": {"type": "boolean"},
                }
            )
        ),
        "parts": array(
            obj(
                {
                    **INVENTORY_SCHEMA["properties"]["parts"]["items"]["properties"],
                    "attachment": {"type": "string", "enum": ["body", "handle"]},
                }
            )
        ),
    }
)


def valid_box(box):
    return (
        isinstance(box, list)
        and len(box) == 4
        and all(type(v) in (int, float) and 0 <= v <= 1 for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def candidate_indices(timestamps, excluded_times, *, count=9, guard=150):
    """Time-stratified sampling; held-out timestamps are excluded in ALL cameras."""
    if not timestamps or any(a >= b for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("Non-increasing or empty timestamps")
    eligible = [
        i
        for i, t in enumerate(timestamps)
        if all(abs(t - held) > guard for held in excluded_times)
    ]
    if len(eligible) < 3:
        raise ValueError("Too few frames outside validation windows")
    return sorted(
        {eligible[round(k * (len(eligible) - 1) / (count - 1))] for k in range(count)}
    )


def timestamps_for(episode, camera):
    with (episode / "timestamps" / f"{camera}.csv").open() as stream:
        return [float(row["timestamp_raw"]) for row in csv.DictReader(stream)]


def survey_frames(config_path, out):
    import cv2
    from inspect_episode import sheet
    from PIL import Image

    config = json.loads(config_path.read_text())
    episode = (config_path.parent / config["episode"]).resolve()
    audit = json.loads((episode / "audit.json").read_text())
    if digest(audit["source"]) != audit["sha256"]:
        raise ValueError("Raw HDF5 hash changed since extraction")
    times = {
        c: timestamps_for(episode, c)
        for c in audit["streams"]
        if c.endswith("_color") or c.startswith("RGB_Camera")
    }
    excluded = [
        times[f["camera"]][f["frame_index"]]
        for f in config["frames"]
        if f["role"] == "validation"
    ]
    frames, sheets, videos = [], [], {}
    for camera, ts in times.items():
        info = audit["streams"][camera]
        if not info["frame_timestamp_count_match"] or len(ts) != info["decoded_frames"]:
            raise ValueError(f"Frame/timestamp mismatch: {camera}")
        selected = set(candidate_indices(ts, excluded))
        for frame in config["frames"]:
            if frame["role"] == "source" and frame["camera"] == camera:
                index = frame["frame_index"]
                if any(abs(ts[index] - held) <= 150 for held in excluded):
                    raise ValueError("Source frame overlaps held-out evidence")
                selected.add(index)
        video = Path(info["video"])
        videos[camera] = {"path": str(video), "sha256": digest(video)}
        capture = cv2.VideoCapture(str(video))
        previews = []
        try:
            for index in range(max(selected) + 1):
                ok, bgr = capture.read()
                if not ok:
                    raise ValueError(f"Cannot decode {camera} frame {index}")
                if index not in selected:
                    continue
                frame_id = f"{camera}_{index:06d}"
                rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                path = out / f"{frame_id}.jpg"
                rgb.save(path, quality=96)
                frames.append(
                    {
                        "id": frame_id,
                        "camera": camera,
                        "frame_index": index,
                        "timestamp_raw": ts[index],
                        "image": path.name,
                        "sha256": digest(path),
                    }
                )
                previews.append((frame_id, rgb))
        finally:
            capture.release()
        timeline = out / f"{camera}_survey.jpg"
        sheet(previews, timeline, columns=3, width=640, height=430)
        sheets.append(timeline)
    manifest = {
        "schema_version": 1,
        "target": config["target"],
        "source_hdf5": audit["source"],
        "source_sha256": audit["sha256"],
        "videos": videos,
        "frames": frames,
        "source_frame_ids": [
            f"{f['camera']}_{f['frame_index']:06d}"
            for f in config["frames"]
            if f["role"] == "source"
        ],
        "held_out_timestamps": excluded,
        "held_out_guard_raw": 150,
        "timestamp_unit": audit["timestamp_unit_interpretation"],
        "synchronization": "No cross-camera 3D fusion; timestamps used for exclusion only",
    }
    save(out / "frames.json", manifest)
    return manifest, sheets


def infer(out, name, images, prompt, schema, model=None, reasoning=None):
    """A structured vision call, with prompts/results and model identity recorded."""
    schema_path, result_path = out / f"{name}.schema.json", out / f"{name}.json"
    save(schema_path, schema)
    prompt = "Use only the attached images. Do not use tools or read workspace files. " + prompt
    (out / f"{name}.prompt.txt").write_text(prompt)
    command = [
        "codex",
        "exec",
        "--ephemeral",
        "--skip-git-repo-check",
        "--disable",
        "shell_tool",
        "-c",
        'service_tier="default"',
        "--sandbox",
        sandbox_mode("read-only"),
        "-C",
        str(out),
        "--json",
        "--output-schema",
        str(schema_path),
        "-o",
        str(result_path),
    ]
    if model:
        command.extend(["--model", model])
    if reasoning:
        command.extend(["-c", f'model_reasoning_effort="{reasoning}"'])
    for path in images:
        command.extend(["--image", str(path)])
    command.append("-")
    save(
        out / f"{name}.invocation.json",
        {
            "command": command,
            "backend": "Codex CLI vision inference",
            "model": model or "CLI default",
            "reasoning": reasoning or "CLI default",
            "images": {p.name: digest(p) for p in images},
        },
    )
    print(f"{name}: observing {len(images)} images", flush=True)
    with (
        (out / f"{name}.events.jsonl").open("w") as log,
        (out / f"{name}.stderr.log").open("w") as errors,
    ):
        subprocess.run(
            command,
            input=prompt,
            text=True,
            stdout=log,
            stderr=errors,
            check=True,
            timeout=600,
        )
    # Observation must depend on attached RGB alone, not files/previous assets.
    for line in (out / f"{name}.events.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event.get("item", {}).get("type") not in {
            None,
            "agent_message",
            "reasoning",
        }:
            raise ValueError("Observer used tools instead of attached RGB evidence")
    return json.loads(result_path.read_text())


def make_crops(out, manifest, survey):
    from PIL import Image

    frames = {f["id"]: f for f in manifest["frames"]}
    selections = survey["selections"]
    if not 6 <= len(selections) <= 12:
        raise ValueError("Survey must choose 6..12 complementary frames")
    if not set(manifest["source_frame_ids"]).issubset(
        s["frame_id"] for s in selections
    ):
        raise ValueError("Survey omitted the original source viewpoint")
    crops, used = [], set()
    for selection in selections:
        frame_id, box = selection["frame_id"], selection["bbox"]
        if frame_id not in frames or frame_id in used or not valid_box(box):
            raise ValueError(f"Invalid/duplicate selection: {selection}")
        used.add(frame_id)
        frame = frames[frame_id]
        with Image.open(out / frame["image"]) as image:
            width, height = image.size
            pixels = [
                round(box[0] * width),
                round(box[1] * height),
                round(box[2] * width),
                round(box[3] * height),
            ]
            if min(pixels[2] - pixels[0], pixels[3] - pixels[1]) < 64:
                raise ValueError(f"Target crop too small: {frame_id}")
            path = out / f"crop_{frame_id}.png"
            image.crop(pixels).save(path)
        crops.append(
            {
                **frame,
                "crop": path.name,
                "crop_xyxy": pixels,
                "crop_sha256": digest(path),
                "selection_reason": selection["reason"],
            }
        )
    if len({f["camera"] for f in crops}) < 2:
        raise ValueError("Structure observation requires at least two camera views")
    return crops


def validate_inventory(inventory, crops, *, profile="cabinet"):
    if profile not in {"cabinet", "teapot"}:
        raise ValueError(f"Unsupported structure profile: {profile}")
    frames = {f["id"]: f for f in crops}
    views = inventory["views"]
    if len(views) != len(frames) or {v["frame_id"] for v in views} != set(frames):
        raise ValueError("Every selected view must be assessed exactly once")
    open_views = [
        v
        for v in views
        if profile == "cabinet"
        and v["interior_visible"]
        and v["door_state"] in ("open", "partial")
    ]
    if profile == "cabinet" and len(open_views) < 2:
        raise ValueError(
            "Insufficient interior evidence: need at least two open/partial frames"
        )
    if len({f["camera"] for f in crops}) < 2:
        raise ValueError("Need at least two cameras")
    if inventory["conflicts"]:
        raise ValueError(f"Unresolved structure conflicts: {inventory['conflicts']}")
    if not inventory["parts"] or not any(
        p["certainty"] == "observed" for p in inventory["parts"]
    ):
        raise ValueError("Empty or entirely tentative part inventory")
    attachments = {"body", "handle"} if profile == "teapot" else {"carcass", "door"}
    ids = set()
    for part in inventory["parts"]:
        name = part["id"]
        if (
            not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name)
            or name in ids
            or "__" in name
        ):
            raise ValueError(f"Invalid/duplicate part id: {name}")
        ids.add(name)
        if part["attachment"] not in attachments:
            raise ValueError("Invalid attachment")
        if part["certainty"] not in {"observed", "tentative"}:
            raise ValueError("Invalid certainty")
        if not part["evidence"]:
            raise ValueError(f"No visual evidence for {name}")
        for evidence in part["evidence"]:
            if evidence["frame_id"] not in frames or not valid_box(evidence["bbox"]):
                raise ValueError(f"Invalid evidence for {name}")
        if (
            part["certainty"] == "observed"
            and len({e["frame_id"] for e in part["evidence"]}) < 2
        ):
            raise ValueError(f"Observed part needs corroboration in two frames: {name}")
    if (
        profile == "teapot"
        and {
            part["attachment"]
            for part in inventory["parts"]
            if part["certainty"] == "observed"
        }
        != attachments
    ):
        raise ValueError(
            "Teapot evidence must corroborate both the vessel and its bail handle"
        )
    return inventory


def structure_packet(output, manifest, crops, inventory, model, reasoning, profile):
    from inspect_episode import sheet
    from PIL import Image

    validate_inventory(inventory, crops, profile=profile)
    image_path = output / "multiview.png"
    sheet(
        [(f["id"], Image.open(output / f["crop"])) for f in crops],
        image_path,
        columns=3,
        width=640,
        height=640,
    )
    return dict(
        status="ready",
        schema_version=1,
        profile=profile,
        target=manifest["target"],
        source_hdf5=manifest["source_hdf5"],
        source_sha256=manifest["source_sha256"],
        backend="Codex CLI vision inference",
        model=model or "CLI default",
        reasoning=reasoning or "CLI default",
        inventory=inventory,
        crops=crops,
        image=image_path.name,
        image_sha256=digest(image_path),
        held_out_timestamps=manifest["held_out_timestamps"],
        held_out_guard_raw=manifest["held_out_guard_raw"],
        metric_geometry_verified=False,
        physical_parameters_measured=False,
    )


def observe(config, output, model=None, reasoning=None, *, profile="cabinet"):
    output.mkdir(parents=True, exist_ok=False)
    state = {"status": "running"}
    try:
        manifest, sheets = survey_frames(config, output)
        teapot = profile == "teapot"
        survey_focus = (
            "Select 6 to 12 complementary frames from at least two cameras, including "
            "clear resting side and overhead views, bail mounts, spout, seated lid, "
            "and useful frames of lifting or pouring. Favor views where the bail arc "
            "is distinguishable from the body. In handle_state, open means raised, "
            "closed means lowered and unknown means obscured or ambiguous. "
            if teapot
            else "Select 6 to 12 complementary frames: closed FRONT FACE, partially open, wide open, "
            "unoccluded cavity, inside door, side/back if visible. Prioritize interior visibility "
            "and multiple cameras; include a near-frontal open-cavity view, not just overhead/side "
            "views. Use at least two widely separated open times, so hands/contents moving away "
            "can uncover different structural details. Use at least two cameras. "
        )
        survey = infer(
            output,
            "survey",
            sheets,
            f"Inspect ONLY the attached raw-video contact sheets for target {manifest['target']}. "
            "Do not call tools, access files, inspect existing assets, or generate code. "
            "Each tile is labeled with a frame_id. Survey ALL cameras and time states. "
            f"You MUST include these original source viewpoints: {manifest['source_frame_ids']}. "
            + survey_focus
            + "For each selection give a tight bbox [left,top,right,bottom] normalized to the "
            "INDIVIDUAL FULL VIDEO FRAME, including the whole object and moving part. "
            "Do not select a different object or infer unseen parts. Return JSON.",
            TEAPOT_SURVEY_SCHEMA if teapot else SURVEY_SCHEMA,
            model,
            reasoning,
        )
        crops = make_crops(output, manifest, survey)
        save(output / "crops.json", crops)
        inventory_focus = (
            "Compare the vessel, spout, seated lid and its grip, mounting ears or pins, "
            "and the continuous bail. Use attachment body for fixed geometry and handle for "
            "the moving bail. Do not infer a lid hinge or an exposed cavity. Report handle_state "
            "as open when raised, closed when lowered, partial when between them and unknown "
            "when ambiguous. Describe any visible relative handle motion; pouring or camera "
            "perspective alone cannot establish it. "
            if teapot
            else "Inspect cavity boundaries, horizontal/vertical partitions, shelves, trays, "
            "door liner/pockets, supports, hinge side, exterior panels and handles. "
            "Use attachment carcass for fixed structure or door for parts moving with the door. "
        )
        inventory = infer(
            output,
            "inventory",
            [output / f["crop"] for f in crops],
            f"Target: {manifest['target']}. Images in attachment order correspond to frame_ids: "
            f"{[f['id'] for f in crops]}. Inspect every crop and compare camera views. "
            "Use ONLY attached RGB; no tools, previous models, category templates or code. "
            "Build a structural inventory BEFORE reconstruction. "
            + inventory_focus
            + "Distinguish permanent parts from hands, other objects, shadows and occluders. "
            "List each physical component instance with a stable lowercase snake_case id. "
            "Use observed only when supported by at least two DIFFERENT frames; otherwise use tentative. "
            "Evidence bbox is normalized to the individual crop. Give relative dimensions without "
            "claiming metric measurements. Record uncertain thickness/depth, regions actually visible "
            "and unresolved conflicts. In conflicts include only mutually incompatible visible "
            "observations about part geometry or attachment that cannot be reconciled after "
            "accounting for viewpoint or occlusion. Record perspective, missing views and "
            "unmeasurable motion or dimensions in unobserved_regions. Return JSON.",
            TEAPOT_INVENTORY_SCHEMA if teapot else INVENTORY_SCHEMA,
            model,
            reasoning,
        )
        state = structure_packet(
            output, manifest, crops, inventory, model, reasoning, profile
        )
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save(output / "structure.json", state)
    print(output / "structure.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        type=Path,
        help="Episode inputs config; validation frames stay held out",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model")
    parser.add_argument("--reasoning", choices=["low", "medium", "high", "xhigh"])
    parser.add_argument("--profile", choices=["cabinet", "teapot"], default="cabinet")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "outputs"
    out = args.output.resolve()
    if not out.is_relative_to(root) or out == root:
        raise ValueError("Output must be a new directory in this worktree outputs/")
    observe(
        args.config.resolve(), out, args.model, args.reasoning, profile=args.profile
    )


if __name__ == "__main__":
    main()
