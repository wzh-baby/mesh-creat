"""Survey calibrated RGB views and ask the configured vision observer for pixel evidence."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from articulation_views import EpisodeViews
from inspect_episode import sheet
from observe_articulation import STRING, array, infer, obj, valid_box
from tracking_spec import write_json


def observe(episode, target, out):
    v = EpisodeViews(episode)
    out.mkdir(parents=True, exist_ok=True)
    # Choose a common part of the recording that all calibrated cameras cover.
    ts = v.times[v.reference]
    first = max(t[0] for t in v.times.values())
    last = min(t[-1] for t in v.times.values())
    refs = np.linspace(
        np.searchsorted(ts, first), np.searchsorted(ts, last) - 1, 19, dtype=int
    ).tolist()
    frames = v.frames(dict.fromkeys(v.cameras, refs), out / "survey")
    sheets = []
    for cam in v.cameras:
        path = out / f"{cam}_timeline.jpg"
        items = [
            (f"{cam} ref={ref}", Image.open(frames[cam, ref]["rgb"])) for ref in refs
        ]
        sheet(items, path, columns=4, width=420, height=310)
        sheets.append(path)
    integer = {"type": "integer"}
    survey = infer(
        out,
        "survey_selection",
        sheets,
        f"Find the instance {target['name']} in the supplied timeline. Select an unobstructed closed/rest "
        "reference frame, other frames with distinguishable mechanism states, and one normalized bounding box "
        "per usable camera covering the complete object through its motion. The ref numbers refer to capture "
        "frames. You may request intermediate frames between the displayed refs. List occluding hands or "
        "foreign objects. If no interaction is visible return an empty states list.",
        obj(
            dict(
                rest=integer,
                states=array(integer),
                regions=array(obj(dict(camera=STRING, box=array({"type": "number"})))),
                exclusions=array(STRING),
            )
        ),
    )
    refs = sorted({survey["rest"], *survey["states"]})
    regions = {r["camera"]: r["box"] for r in survey["regions"]}
    if len(regions) < 2 or any(
        c not in v.cameras or not valid_box(b) for c, b in regions.items()
    ):
        raise ValueError("Visual survey did not identify two calibrated target views")
    rows = v.frames(dict.fromkeys(regions, refs), out / "states")
    crops = []
    for (c, ref), row in rows.items():
        im = Image.open(row["rgb"])
        bounds = (
            (np.array(regions[c]) * [im.width, im.height, im.width, im.height])
            .round()
            .astype(int)
        )
        x, y, _, _ = bounds
        crop = im.crop(tuple(bounds))
        page = Image.new("RGB", (crop.width, crop.height + 36))
        page.paste(crop, (0, 36))
        ImageDraw.Draw(page).text(
            (4, 4), f"{c} ref={ref}   crop pixel (0,0) = source ({x},{y})", fill="white"
        )
        path = out / f"{c}-{ref}-crop.jpg"
        page.save(path)
        crops.append(path)
    prompt = """Return a JSON observation document inside the 'observations' string. The target is TARGET.
Use full source pixel coordinates, adding crop offsets. Exclude occluders and items placed inside the target.
Model a stationary rectangular housing only when supported. Otherwise return {"unsupported":"reason"}.
The local right-handed frame is +X right across the facade, +Y up, +Z outward. Bounds are two 3-vectors
normalized by the housing width, height and depth, from the bottom-left-back corner. A flush facade is z=1.
Use {"rest":N, "primary_camera":"...", "whole_views":["...", "..."], "interior_frame":N,
"corners":{"camera":{"xyz":[u,v]}}, "cavities":[{"bounds":[lo,hi],"evidence":"..."}],
"parts":[...]} . Replace xyz with three binary digits denoting left/right, bottom/top and back/front.
If the object has an interior, select multiple clear open frames from different cycles, preferably empty.
Return interior_frames=[ref,...] including interior_frame. For each cavity use id, face (+X,+Y,+Z),
profile (rectangular, circular, polygon), views=[{camera,ref,role,opening,floor_seams,rim}].
Use full-resolution pixels. Reserve a distinct camera as role=check and use at least two other calibrated cameras as fit.
Opening corner labels are bl,br,tr,tl in opening-plane axes (XY for +Z, ZX for +Y, YZ for +X).
Annotate only visible corners. floor_seams maps left/right to points on the floor-side intersections behind the lip.
If a horizontal disc is visible, add attachment={id,shape:"horizontal_disc"} and ordered samples of its same visible rim
in each view as rim=[[u,v],...]. For circular mouths supply opening_rim samples instead of corners; for polygonal mouths
give perimeter_order and labeled opening points. Mark matching rear corners as back only where identifiable.
If insufficient calibrated evidence exists, use explicit inferred bounds and explain missing observations. Record
panel landmarks at each selected open time to register the moving occluder. All identified rotary controls should
use shape=dial even when their motion is unobserved; record pointer observations independently.
Use only actual visible housing corners at rest. Label at least four noncoplanar corners in two views each.
Use only unobstructed complete same-state whole_views. Use rest as interior_frame if no open state.
Parts are in parent-first order with ASCII id, parent ('body' is root), shape ('panel','dial','bow'), bounds,
and evidence text. A rectangular moving panel may have cutout=true. Bounds may exceed the housing for handles.
For a panel or sliding control, mark a consistent visible landmark at its frontmost depth: landmark=[u,v]
in primary_camera at rest and states=[{"ref":N,"fit":{"cam":[u,v]},"check":{"different_cam":[u,v]}}].
For a facade dial, use lines=[{"ref":N,"fit":{"cam":[endpoint1,endpoint2]},
"check":{"different_cam":[endpoint1,endpoint2]}}] at rest and >=2 independent later times. Endpoint order
must track the same visible marker; ambiguous marks cannot establish absolute turns. Use empty states/lines
for unresolved controls; give the reason. Never fabricate missing landmarks or hidden depth measurements.
For dials with a visible raised grip use grip_axis=[dx,dy] in the facade plane. Supply exclusions as {camera:[{"refs":[N],"label":"...","point":[u,v]}]} where each point is on a foreign object or hand in normalized FULL image coordinates. Select separate points when those objects move. Identify fixed attachments by naming their parent and omit independent motion evidence. Mark estimated
cavity depth, wall thickness and unsupported regions as inferred. Empty parts is valid for a rigid housing."""
    doc = infer(
        out,
        "part_inventory",
        crops,
        prompt.replace("TARGET", target["name"]),
        obj(dict(observations=STRING)),
    )
    import json

    observations = json.loads(doc["observations"])
    if "unsupported" in observations:
        raise ValueError(observations["unsupported"])
    if observations["rest"] != survey["rest"]:
        raise ValueError("Inventory changed its registered rest frame")
    observations.update(
        source_sha256=v.audit["sha256"],
        target_key=target["target_key"],
        schema_version=1,
    )
    write_json(out / "observations.json", observations)
    return observations
