"""Publish individual verified assets and index the downloadable subset of a recording."""
import argparse
import fcntl
import inspect
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from fidelity_review import NeedsReview
from raw_stage_cache import Stages, read
from sam3d_common import digest
from tracking_spec import write_json


def object_stages(name, fidelity, collision_only):
    stages = ["collision_delivery"] if collision_only else ["physics", "preview"]
    if fidelity and not collision_only:
        stages.append("fidelity")
    return [f"{name}/{stage}" for stage in stages]


def pack_object(output, name, entries, fidelity, destination, collision_only=False):
    asset = output / name / ("collision-asset" if collision_only else "asset")
    stages = object_stages(name, fidelity, collision_only)
    members = {}
    for stage in stages:
        for relative, expected in entries[stage]["files"].items():
            file = output / relative
            if file.is_relative_to(asset):
                members[file.relative_to(asset).as_posix()] = expected
    required = {"visual.glb", "validation.json"}
    if collision_only:
        from collision_delivery import REQUIRED_FILES
        required.update(REQUIRED_FILES)
    else:
        required.update({"model.urdf", "model.usdz", "physics.json",
                         "orthographic.jpg", "collision-wireframe.png"})
        if fidelity:
            required.add("fidelity.json")
    if missing := required - members.keys():
        raise ValueError(f"{name} missing asset products: {sorted(missing)}")
    write_object_archive(asset, members, destination, name, collision_only)


def write_object_archive(asset, members, destination, name, collision_only):
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / "asset.zip"
        with ZipFile(path, "w", ZIP_DEFLATED) as archive:
            for member in sorted(members):
                if digest(asset / member) != members[member]:
                    raise ValueError(f"{name} stage checksum mismatch: {member}")
                archive.write(asset / member, member)
            record = dict(id=name, root=".", files=sorted(members))
            if collision_only:
                record["physics_estimation"] = "skipped"
            archive.writestr("asset_manifest.json", json.dumps(dict(schema_version=1, objects=[record], scene_files=[])))
        with ZipFile(path) as archive:
            if archive.testzip():
                raise ValueError("Damaged object archive")
        path.replace(destination)


def pack_batch(output, entries, names, extras, filename):
    """Read only published object ZIPs and optional scene products."""
    with TemporaryDirectory(dir=output) as tmp:
        path = Path(tmp) / filename
        if filename == "asset.zip" and len(names) == 1:
            shutil.copyfile(output / entries[names[0]]["archive"], path)
        else:
            manifest = dict(schema_version=1, objects=[], scene_files=[])
            with ZipFile(path, "w", ZIP_DEFLATED) as archive:
                for name in names:
                    with ZipFile(output / entries[name]["archive"]) as source:
                        record, = json.loads(source.read("asset_manifest.json"))["objects"]
                        root = Path(name) / ("asset" if any(p.suffix == ".xml" for p in extras) else "")
                        for member in record["files"]:
                            with source.open(member) as src, archive.open((root / member).as_posix(), "w", force_zip64=True) as dst:
                                shutil.copyfileobj(src, dst)
                        manifest["objects"].append({**record, "root": root.as_posix()})
                for file in extras:
                    member = file.relative_to(output).as_posix()
                    archive.write(file, member)
                    manifest["scene_files"].append(member)
                archive.writestr("asset_manifest.json", json.dumps(manifest, indent=2))
        path.replace(output / filename)


def publish_object(output, cache, name, row, fidelity, collision_only=False):
    try:
        slug = re.sub(r"[^\w-]+", "-", row["label"]).strip("-")[:64] or "asset"
        relative = Path("deliveries") / f"{name}-{slug}.zip"
        deps = object_stages(name, fidelity, collision_only)
        key = [inspect.getsource(pack_object), inspect.getsource(write_object_archive),
               fidelity, collision_only, str(relative)]
        cache.stage(name + "/package", key, deps, [str(relative)],
                    lambda: pack_object(output, name, cache.entries, fidelity, output / relative, collision_only),
                    clean=[])
        row.update(delivery="ready", archive=relative.as_posix())
        row.pop("error", None)
    except Exception as exc:
        row.update(delivery="failed", error=str(exc))
        row.pop("archive", None)


def deliver_batch(output, cache, targets, process, fidelity, scene=None, batch_name="assets.zip", *, collision_only=False):
    """Publish verified object archives independently, then assemble the optional batch archive."""
    entries = {t["name"]: dict(label=t.get("label", t["name"]), processing="pending",
                                delivery="pending",
                                physics_estimation="skipped" if collision_only else "required") for t in targets}
    index = dict(schema_version=1, objects=entries, status="running", batch_filename=batch_name,
                 fidelity_review=False if collision_only else fidelity, collision_only=collision_only)
    def publish():
        if not cache.plan:
            write_json(output / "delivery.json", index)
    publish()
    ready = []
    for target in targets:
        name = target["name"]
        row = entries[name]
        try:
            row["processing"] = "running"
            publish()
            if target.get("error"):
                raise NeedsReview(target["error"])
            process(target)
            row.update(processing="complete", delivery="packaging")
            publish()
        except Exception as exc:
            row.update(processing="needs_review" if isinstance(exc, NeedsReview) else "failed",
                       delivery="unavailable", error=str(exc))
            publish()
            continue
        publish_object(output, cache, name, row, index["fidelity_review"], collision_only)
        if row["delivery"] == "ready":
            ready.append(target)
        publish()
    names = [t["name"] for t in ready]
    extras, extra_deps = [], []
    if names and scene:
        try:
            extras, extra_deps = scene(ready)
        except Exception as exc:
            index["scene_error"] = str(exc)
    index["scene_files"] = {str(p.relative_to(output)): digest(p) for p in extras if p.is_file()}
    index["scene_objects"] = names
    return finalize_delivery(output, cache, index, extras, extra_deps)


def finalize_delivery(output, cache, index, extras, extra_deps=()):
    entries = index["objects"]
    names = [name for name, row in entries.items() if row["delivery"] == "ready"]
    batch_name = index["batch_filename"]
    index.pop("archive_error", None)
    index.pop("archive", None)
    if names:
        try:
            cache.stage("package", [inspect.getsource(pack_batch), names, batch_name,
                                    {str(p.relative_to(output)): index["scene_files"].get(str(p.relative_to(output)))
                                     for p in extras}],
                        [n + "/package" for n in names] + (list(extra_deps) if cache.plan else []), [batch_name],
                        lambda: pack_batch(output, entries, names, extras, batch_name), clean=[])
            index["archive"] = batch_name
        except Exception as exc:
            index["archive_error"] = str(exc)
    if not cache.plan and "archive" not in index:
        (output / batch_name).unlink(missing_ok=True)
    if not names:
        review = entries and all(r["processing"] == "needs_review" for r in entries.values())
        index["status"] = "needs_review" if review else "failed"
    elif len(names) == len(entries) and "archive" in index and "scene_error" not in index:
        index["status"] = "complete"
    else:
        index["status"] = "partial"
    if not cache.plan:
        write_json(output / "delivery.json", index)
        cache.data.update(status=index["status"], delivery="delivery.json")
        cache.data.pop("needs_review", None)
        cache.save()
        if not names:
            reasons = "; ".join(f"{n}: {r.get('error', 'unavailable')}" for n, r in entries.items())
            if index["status"] == "needs_review":
                raise NeedsReview(reasons)
            raise RuntimeError(f"No downloadable objects: {reasons}")
    return index


def redeliver(output):
    """Republish completed stages without opening the recording or invoking reconstruction."""
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index = read(output / "delivery.json")
        manifest = read(output / "pipeline_manifest.json")
        cache = Stages(output, Path(manifest["source"]), manifest["source_sha256"], False)
        for name, row in index["objects"].items():
            if row["processing"] == "complete":
                publish_object(output, cache, name, row, index["fidelity_review"], index.get("collision_only", False))
                write_json(output / "delivery.json", index)
        extras = []
        if index.get("scene_files"):
            ready = [n for n, r in index["objects"].items() if r["delivery"] == "ready"]
            files = index["scene_files"]
            if ready == index["scene_objects"] and all(
                (output / p).is_file() and digest(output / p) == expected for p, expected in files.items()
            ):
                extras = [output / p for p in files]
                index.pop("scene_error", None)
            else:
                index["scene_error"] = "Scene artifacts no longer match the published object set"
        return finalize_delivery(output, cache, index, extras)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Publish completed object assets from a pipeline output directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = redeliver(args.output.resolve())
    print(result["status"], args.output.resolve() / "delivery.json")
