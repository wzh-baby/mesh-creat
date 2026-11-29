"""Read time-matched, undistorted views in the validated metric reference camera frame."""

import cv2
import numpy as np
from articulation_views import EpisodeViews


def sample_episode(episode, folder, source, additional_cameras=(), reference_frames=()):
    views = EpisodeViews(episode, additional_cameras)
    rejected = set(additional_cameras) - views.cameras.keys()
    if rejected:
        raise ValueError(f"Additional cameras failed calibration: {sorted(rejected)}")
    cameras = sorted(views.cameras, key=lambda c: (c != "RGB_Camera0", c))
    if len(cameras) < 2:
        raise ValueError(
            "Metric HDF5 reconstruction requires two image-verified cameras"
        )
    first = max(t[0] for t in views.times.values())
    last = min(t[-1] for t in views.times.values())
    times = views.times[views.reference]
    eligible = np.flatnonzero((times >= first) & (times <= last))
    if len(eligible) < 2:
        raise ValueError("No overlapping sequence of calibrated camera timestamps")
    sampled = eligible[
        np.linspace(0, len(eligible) - 1, min(8, len(eligible)), dtype=int)
    ].tolist()
    refs = sorted(set(sampled) | set(reference_frames))
    frames = views.frames(dict.fromkeys(cameras, refs), folder)
    result = []
    for name in cameras:
        k, d, rot, t = views.cameras[name]
        mat = np.eye(4)
        mat[:3, :3] = cv2.Rodrigues(rot)[0]
        mat[:3, 3] = t
        for ref in refs:
            row = frames[name, ref]
            image = cv2.imread(row["rgb"])
            if image is None or not cv2.imwrite(row["rgb"], cv2.undistort(image, k, d)):
                raise OSError(f"Could not rectify {name} at frame {ref}")
            result.append(
                dict(
                    **row,
                    intrinsics=k.tolist(),
                    world_to_camera=mat.tolist(),
                    distortion=[0.0] * 5,
                )
            )
    import h5py

    with h5py.File(source) as handle:
        sop = handle.get("dataset/meta/task_sop")
        task = str(sop.attrs.get("overallDescription", "")) if sop is not None else ""
    return {
        "frames": result,
        "format": "calibrated_hdf5",
        "task": task,
        "metric_reference": views.reference,
    }
