"""Inventory physical instances over the sampled timeline and ground them in photographs."""
import numpy as np
from observe_articulation import STRING, array, infer, obj
from PIL import Image, ImageDraw


def select_instances(targets, selectors=()):
    """Assign stable IDs before applying explicit ID or label selectors."""
    requested = {s.strip().casefold() for s in selectors}
    matched = set()
    result = []
    for i, target in enumerate(targets, 1):
        name = f"object-{i:02d}"
        hits = requested.intersection((name, target["label"].strip().casefold()))
        if hits or not requested:
            result.append({**target, "name": name})
            matched.update(hits)
    if requested - matched:
        available = [f"object-{i:02d} ({t['label']})" for i, t in enumerate(targets, 1)]
        raise ValueError(f"Unknown targets {sorted(requested - matched)}. Available: {available}")
    return result


def propose(frames, out, target=None):
    out.mkdir(exist_ok=True, parents=True)
    frames = sorted(frames, key=lambda r: (r.get("reference_frame", r["frame"]), str(r["camera"])))
    # Each tile has an explicit row ID. Unsynchronized streams never share a synthetic timestamp.
    images, sizes = [], []
    for start in range(0, len(frames), 9):
        rows = frames[start:start + 9]
        sheet = Image.new("RGB", (1080, 270 * ((len(rows) + 2) // 3)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(rows):
            x, y = (i % 3) * 360, (i // 3) * 270
            with Image.open(row["rgb"]) as original:
                sizes.append(np.array(original.size * 2) - 1)
                sheet.paste(original.convert("RGB").resize((360, 240)), (x, y))
            slot = row.get("reference_frame", row["frame"])
            draw.text((x+3, y+245), f"view {start+i} | camera {row['camera']} | time {slot}", fill="black")
        path = out / f"views-{start:04d}.jpg"
        sheet.save(path)
        images.append(path)
    synchronized = "reference_frame" in frames[0]
    goal = (f"Find precisely this explicitly selected instance: {target}. " if target else
            "List ALL distinct physical objects visible anywhere in these scene views. Include stationary "
            "and background objects even when someone manipulates another object. Include separate "
            "instances of the same kind. Exclude people, body parts and room surfaces. ")
    view_rule = ("Choose multiple cameras at one common labeled time for each instance. " if synchronized else
                 "Choose several clear views from different frames or cameras for each instance. ")
    schema = obj({"targets": array(obj({"label": STRING, "role": {"type": "string", "enum":
        ["transferred", "receiver", "manipulated", "stationary"]}, "observations": array(obj({
            "view": {"type": "integer"}, "box": array({"type": "number"})}))}))})
    response = infer(out, "target_locations", images, goal + view_rule +
        "Give a concise descriptive label. Inventory each object exactly once, ordered by first appearance, "
        "left to right for ties. Include objects even with insufficient views. For each observation give "
        "the labeled view number and tight [left,top,right,bottom] normalized 0..1 within its photo tile.", schema)
    result = []
    for item in response["targets"]:
        observations = []
        seen = set()
        for obs in item["observations"]:
            i = obs["view"]
            box = np.asarray(obs["box"], dtype=float)
            if i not in range(len(frames)) or i in seen or box.shape != (4,) or not (
                np.all((box >= 0) & (box <= 1)) and np.all(box[:2] < box[2:])
            ):
                continue
            row = frames[i]
            key = "reference_frame" if synchronized else "frame"
            observations.append({"camera": row["camera"], key: row[key], "box": (box * sizes[i]).tolist()})
            seen.add(i)
        if synchronized and observations:
            groups = {}
            for view in observations:
                groups.setdefault(view["reference_frame"], []).append(view)
            rest = (target or {}).get("preferred_rest_frame")
            if rest is not None:
                observations = groups.get(rest, [])
            else:
                observations = max(groups.values(), key=lambda group: len({v["camera"] for v in group}))
        result.append(dict(label=item["label"], role=item["role"], observations=observations))
    if not result or (target and len(result) != 1):
        raise ValueError("Could not ground the requested target inventory in the recording")
    return {"targets": result}
