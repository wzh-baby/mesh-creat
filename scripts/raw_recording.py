"""Sample aligned RealSense RGB-D archives without unpacking the whole recording."""

import json
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np


def metadata(archive, session=None):
    names = [n for n in archive.namelist() if PurePosixPath(n).name == "metadata.json"]
    if session is not None:
        names = [name for name in names if str(PurePosixPath(name).parent) == session]
    if len(names) != 1:
        choices = sorted(
            str(PurePosixPath(name).parent)
            for name in archive.namelist()
            if PurePosixPath(name).name == "metadata.json"
        )
        raise ValueError(
            f"Select one RealSense recording with --session. Available: {', '.join(choices)}"
        )
    return json.loads(archive.read(names[0])), PurePosixPath(names[0]).parent


def calibration(cam, source):
    def matches(other):
        return other.get("device", {}).get("serial") == cam["device"]["serial"] and all(
            other.get("stream", {}).get(k) == cam["stream"][k]
            for k in ("height", "width")
        )

    if cam.get("color_intrinsics"):
        return cam["color_intrinsics"], source.name
    for path in sorted(source.parent.glob("*.zip")):
        if path == source:
            continue
        try:
            with ZipFile(path) as archive:
                other, _ = metadata(archive)
            for item in other.get("cameras", [other]):
                if matches(item) and item.get("color_intrinsics"):
                    return item["color_intrinsics"], path.name
        except (BadZipFile, ValueError, KeyError):
            continue
    return None, None


def decode_video(archive, member, indices, shape, dtype, *, depth):
    # OpenCV's FFmpeg backend can preserve gray16le when RGB conversion is disabled.
    # Stream once in display order to keep depth and color aligned by recorded index.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(member).name
        with archive.open(member) as src, path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        try:
            if not capture.isOpened() or (
                depth and not capture.set(cv2.CAP_PROP_CONVERT_RGB, 0)
            ):
                raise ValueError(
                    f"Cannot open {'16-bit depth' if depth else 'color'} video {member}"
                )
            previous = -1
            for index in indices:
                for _ in range(previous, index):
                    if not capture.grab():
                        raise ValueError(
                            f"Video ended before frame {index} in {member}"
                        )
                ok, frame = capture.retrieve()
                if not ok or frame.shape != shape or frame.dtype != dtype:
                    raise ValueError(
                        f"Unexpected video encoding or dimensions in {member} frame {index}"
                    )
                previous = index
                yield frame
        finally:
            capture.release()


def read_binary(archive, member, indices, size, count, dtype, shape):
    if archive.getinfo(member).file_size != size * count:
        raise ValueError(f"Frame count or dimensions disagree with {member}")
    with archive.open(member) as data:
        for index in indices:
            data.seek(int(index) * size)
            yield np.frombuffer(data.read(size), dtype=dtype).reshape(shape)


def sample(source, folder, session=None, extra_frames=()):
    folder.mkdir(parents=True)
    frames, skipped = [], []
    with ZipFile(source) as archive:
        meta, parent = metadata(archive, session)
        count = meta["frame_count"]
        if count < 2:
            raise ValueError("At least two RGB-D frames are required")
        if any(
            type(frame) is not int or not 0 <= frame < count for frame in extra_frames
        ):
            raise ValueError("A reviewed frame index falls outside the recording")
        indices = np.unique(
            np.r_[
                np.rint(np.linspace(0, count - 1, min(10, count))).astype(int),
                np.asarray(extra_frames, dtype=int),
            ]
        )
        for i, cam in enumerate(meta.get("cameras", [meta])):
            intr, origin = calibration(cam, source)
            stream = cam["stream"]
            if not intr or not stream.get("depth_aligned_to_color"):
                skipped.append(i)
                continue
            height, width = stream["height"], stream["width"]
            scale = stream.get("depth_scale_m", cam.get("depth_scale_m"))
            if not scale or scale <= 0:
                raise ValueError("Missing positive depth_scale_m")
            K = [[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1]]
            if not np.isfinite(K).all() or min(intr["fx"], intr["fy"]) <= 0:
                raise ValueError(f"Invalid camera intrinsics for stream {i}")
            order = (
                cam.get("binary_format", {})
                .get("rgb", {})
                .get("channel_order", "RGB")
                .upper()
            )
            if (
                order not in ("RGB", "BGR")
                or stream.get("depth_format", "z16").lower() != "z16"
            ):
                raise ValueError("Unsupported RGB-D binary encoding")
            rows = [
                {
                    "camera": i,
                    "frame": int(f),
                    "intrinsics": K,
                    "calibration_source": origin,
                    "projection_model": "pinhole approximation",
                    "source_distortion": intr.get("coeffs", []),
                }
                for f in indices
            ]
            for field, dtype, channels in [("rgb", "u1", 3), ("depth", "<u2", 1)]:
                shape = (height, width, 3) if channels == 3 else (height, width)
                size = height * width * channels * np.dtype(dtype).itemsize
                info = cam["files"]
                binary = info.get(field + "_binary")
                files = info.get("video" if field == "rgb" else "depth_video")
                if binary:
                    data = read_binary(
                        archive,
                        str(parent / binary),
                        indices,
                        size,
                        count,
                        dtype,
                        shape,
                    )
                elif files:
                    data = decode_video(
                        archive,
                        str(parent / files),
                        indices,
                        shape,
                        np.dtype(dtype),
                        depth=field == "depth",
                    )
                else:
                    raise ValueError(f"Missing {field} stream in {parent}")
                for row, a in zip(rows, data, strict=True):
                    if stream.get("image_transform") == "vertical flip":
                        a = a[::-1]
                    stem = folder / f"cam{i}-f{row['frame']}"
                    if field == "rgb":
                        path = stem.with_suffix(".png")
                        bgr = a[:, :, ::-1] if binary and order == "RGB" else a
                        if not cv2.imwrite(str(path), bgr):
                            raise OSError(path)
                    else:
                        path = stem.with_suffix(".npy")
                        np.save(path, a.astype("float32") * scale)
                    row[field] = str(path)
            frames.extend(rows)
    if not frames:
        raise ValueError(
            "No aligned stream with recorded or serial-matched color intrinsics"
        )
    return {"frames": frames, "skipped_uncalibrated_or_unaligned_cameras": skipped}
