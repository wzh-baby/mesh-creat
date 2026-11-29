"""Semantic target selection and shared single/multiple-object prompt validation."""

import json
import hashlib
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np

POLICY = json.loads(
    (Path(__file__).resolve().parents[1] / "pipeline_policy.json").read_text()
)
FIXED_CAMERAS = tuple(POLICY["cameras"])
TARGET_FIELDS = (
    "任务物品的种类",
    "容器种类",
    "杯子种类",
    "盘子的种类",
    "矿泉水的种类",
    "笔的种类",
    "茶水杯的种类",
    "托盘",
    "收纳筐",
    "文件夹",
    "桌签",
    "药品的种类",
    "拣货篮",
    "货架",
    "食物的种类",
    "变质食物的种类",
    "不良品隔离箱",
    "喷壶",
    "货篮",
    "坚果分装盒的种类",
    "坚果的种类",
    "密封容器种类",
    "勺子的种类",
    "物品的种类",
    "碗",
    "锅",
    "货架上层摆放的日用品",
    "货架下层摆放的日用品",
    "桌面画架",
    "白板",
    "白板擦",
)

# Dataset annotations may include scene properties that use the same Chinese
# ``*种类`` suffix as object labels.  They are metadata, not reconstruction
# targets, and must not make an otherwise valid episode unusable.
NON_TARGET_KIND_FIELDS = {
    "桌布的种类",
}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        temporary = handle.name
    os.replace(temporary, path)


def semantic_targets(source, target_key=None):
    """Each structured role/value is a target, including repeated object classes."""
    targets = []
    with h5py.File(source, "r") as handle:
        meta = handle.get("dataset/meta")
        if meta is None:
            raise ValueError(
                "This recording has no dataset/meta annotations. "
                "Use asset-pipeline with the recording directly for image-based target selection."
            )
        unknown = {
            key for key in set(meta.attrs) | set(meta) if key.endswith("种类")
        } - set(TARGET_FIELDS) - NON_TARGET_KIND_FIELDS
        if unknown and target_key is None:
            raise ValueError(f"Unrecognized semantic kind fields: {sorted(unknown)}")
        fields = [
            field for field in TARGET_FIELDS if field in meta.attrs or field in meta
        ]
        if target_key is not None:
            field, sep, index_text = target_key.rpartition(":")
            if not sep or not index_text.isdecimal() or (field not in meta.attrs and field not in meta):
                raise ValueError(f"Invalid HDF5 target key: {target_key}")
            fields = [field]
        for field in fields:
            raw = meta.attrs[field] if field in meta.attrs else meta[field][()]
            values = np.asarray(raw).reshape(-1)
            if not len(values):
                raise ValueError(f"Empty target field: {field}")
            for index, value in enumerate(values):
                if target_key is not None and f"{field}:{index}" != target_key:
                    continue
                name = value.decode("utf-8") if isinstance(value, bytes) else str(value)
                name = name.strip()
                if not name or name.lower() in ("none", "null", "无", "未知"):
                    raise ValueError(f"Unknown target in dataset/meta/{field}[{index}]")
                targets.append(
                    {
                        "object_id": len(targets) + 1,
                        "target_key": f"{field}:{index}",
                        "name": name,
                        "semantic_field": field,
                        "value_index": index,
                    }
                )
    if not targets:
        raise ValueError(
            "No supported structured object fields in dataset/meta. Supply explicit semantic metadata before tracking."
        )
    return targets


def load_spec(path, source=None):
    path = Path(path).resolve()
    document = json.loads(path.read_text())
    legacy = "objects" not in document
    objects = [document] if legacy else document["objects"]
    if not objects:
        raise ValueError("At least one target is required")
    ids = [obj.get("object_id") for obj in objects]
    if any(type(value) is not int or value < 1 for value in ids) or len(
        set(ids)
    ) != len(ids):
        raise ValueError("object_id must be unique positive integers")
    explicit_source = source is not None
    source = source or document.get("source")
    if source:
        source = Path(source)
        if explicit_source:
            source = source.resolve()
        elif not source.is_absolute():
            source = path.parent / source
        document["source"] = str(source.resolve())
        expected = semantic_targets(source, document.get("target_key"))
        actual = [
            (obj.get("target_key"), obj.get("name"), obj["object_id"])
            for obj in objects
        ]
        required = [
            (obj["target_key"], obj["name"], obj["object_id"]) for obj in expected
        ]
        if sorted(actual, key=str) != sorted(required, key=str):
            raise ValueError(
                f"Prompt targets do not match HDF5 semantic targets: {required}"
            )
    for obj in objects:
        if not obj.get("streams") or not any(obj["streams"].values()):
            raise ValueError(
                f"Missing initialization for target {obj.get('name', obj['object_id'])}"
            )
        for camera, seeds in obj["streams"].items():
            if camera not in FIXED_CAMERAS:
                raise ValueError(f"Excluded or unknown camera: {camera}")
            if not seeds:
                raise ValueError(f"Empty seed list: {camera}")
            for seed in seeds:
                if seed.get("mask_path"):
                    mask = Path(seed["mask_path"])
                    # Legacy files historically resolve relative paths from cwd.
                    if not mask.is_absolute() and not legacy:
                        mask = path.parent / mask
                    seed["mask_path"] = str(mask.resolve())
    return document, objects, legacy


def object_directory(root, obj, legacy):
    return (
        Path(root)
        if legacy
        else Path(root) / "objects" / f"object_{obj['object_id']:03d}"
    )


def validate_seed(seed, dimensions, frame_count):
    from PIL import Image

    width, height = dimensions
    index = seed.get("frame_index")
    if type(index) is not int or not 0 <= index < frame_count:
        raise ValueError(f"Invalid initialization frame: {index}")
    if seed.get("mask_path"):
        mask = np.asarray(Image.open(seed["mask_path"]).convert("L"))
        if mask.shape != (height, width) or not (mask > 127).any():
            raise ValueError("Seed mask must be nonempty and match the source image")
        return
    for part in seed.get("parts", [seed]):
        points = np.asarray(part.get("points", []), dtype=float)
        labels = np.asarray(part.get("labels", []))
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or not len(points)
            or len(points) != len(labels)
        ):
            raise ValueError("Points must have shape Nx2 and matching labels")
        if (
            not np.isfinite(points).all()
            or np.any(points < 0)
            or np.any(points[:, 0] >= width)
            or np.any(points[:, 1] >= height)
            or not np.isin(labels, [0, 1]).all()
        ):
            raise ValueError("Invalid point coordinates or labels")


def seed_mask(predictor, seed):
    """Use an existing mask or union independently prompted object parts."""
    from PIL import Image

    if seed.get("mask_path"):
        return np.asarray(Image.open(seed["mask_path"]).convert("L")) > 127, []
    masks, scores = [], []
    for part in seed.get("parts", [seed]):
        result, confidence, _ = predictor.predict(
            point_coords=np.asarray(part["points"], dtype=np.float32),
            point_labels=np.asarray(part["labels"]),
            multimask_output=False,
        )
        masks.append(result[0].astype(bool))
        scores.append(float(confidence[0]))
    return np.logical_or.reduce(masks), scores


def validate_episode_source(document, audit):
    source = document.get("source")
    if (
        source
        and hashlib.sha256(Path(source).read_bytes()).hexdigest() != audit["sha256"]
    ):
        raise ValueError("HDF5 source and extracted episode audit do not match")
