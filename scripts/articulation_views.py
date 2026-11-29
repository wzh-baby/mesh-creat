"""Resolve synchronized RGB observations against the original capture timestamps."""

import json
from pathlib import Path

import cv2
import numpy as np

from check_camera_frames import camera, fixed_streams, read_timestamps, sync_tolerance


class EpisodeViews:
    def __init__(self, episode, additional_cameras=()):
        self.base = Path(episode)
        self.audit = json.loads((self.base / "audit.json").read_text())
        calibration = json.loads((self.base / "calibration.json").read_text())
        cross = self.base / "cross_camera_calibration"
        checks = json.loads((cross / "transform_convention_check.json").read_text())
        transforms = json.loads((cross / "camera_to_RGBD0.json").read_text())
        self.reference = self.audit["synchronization"]["reference"]
        self.cameras = {}
        self.times = {}
        self.tolerance_ms = sync_tolerance(self.audit)
        for name in fixed_streams(self.audit, additional_cameras):
            if name != self.reference and not checks.get(name, {}).get(
                "image_consistent"
            ):
                continue
            info = self.audit["streams"][name]
            if not info["frame_timestamp_count_match"]:
                continue
            ts = read_timestamps(self.base, name)
            if np.any(np.diff(ts) <= 0):
                continue
            self.times[name] = ts
            k, d, _ = camera(calibration, name)
            t = np.linalg.inv(transforms[name])
            self.cameras[name] = (k, d, cv2.Rodrigues(t[:3, :3])[0], t[:3, 3])

    def index(self, name, ref):
        if type(ref) is not int or not 0 <= ref < len(self.times[self.reference]):
            raise ValueError(f"Invalid reference frame {ref}")
        t = self.times[self.reference][ref]
        ts = self.times[name]
        idx = int(np.argmin(abs(ts - t)))
        if abs(ts[idx] - t) > self.tolerance_ms:
            raise ValueError(
                f"{name} has no synchronized image for reference frame {ref}"
            )
        return idx, float(ts[idx])

    def frames(self, requests, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        result = {}
        for name, refs in requests.items():
            wanted = {}
            for ref in sorted(set(refs)):
                idx, ts = self.index(name, ref)
                path = directory / f"{name}-{idx:06}.png"
                result[name, ref] = dict(
                    camera=name,
                    frame=idx,
                    reference_frame=ref,
                    timestamp_ms=ts,
                    rgb=str(path.resolve()),
                )
                if not path.exists():
                    wanted[idx] = path
            if not wanted:
                continue
            cap = cv2.VideoCapture(self.audit["streams"][name]["video"])
            try:
                for i in range(max(wanted) + 1):
                    if not cap.grab():
                        raise ValueError(f"Failed to decode {name} frame {i}")
                    if i in wanted:
                        ok, image = cap.retrieve()
                        if not ok or not cv2.imwrite(str(wanted[i]), image):
                            raise OSError(f"Failed to save {wanted[i]}")
            finally:
                cap.release()
        return result

    def project(self, name, points):
        k, d, r, t = self.cameras[name]
        return cv2.projectPoints(
            np.ascontiguousarray(points, dtype=float).reshape(-1, 3), r, t, k, d
        )[0].reshape(-1, 2)
