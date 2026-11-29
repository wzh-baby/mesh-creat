"""Provide cropped RGB views with explicit depth maps to the pinned SAM3D runtime."""

from hashlib import sha256
import inspect
import cv2
import numpy as np
import torch
from sam3d_common import load_pipeline, resolve


def load_external_pipeline(weights, path, config, views):
    pipeline, cfg = load_pipeline(weights, external_depth=True)
    rows = {row["id"]: row for row in config["views"]}
    maps = {}

    for view in views:
        row = rows[view["id"]]
        x0, y0, x1, y1 = view["crop_xyxy"]
        depth = np.load(resolve(path.parent, row["depth"]), mmap_mode="r")[y0:y1, x0:x1]
        if (
            depth.shape != view["rgba"].shape[:2]
            or not np.isfinite(depth).all()
            or np.min(depth) <= 0
        ):
            raise ValueError("Invalid calibrated depth crop")
        v, u = np.mgrid[y0:y1, x0:x1]
        k = np.asarray(row["intrinsics"], dtype=float)
        xy = cv2.undistortPoints(
            np.stack([u, v], -1).astype(np.float32).reshape(-1, 1, 2),
            k,
            np.asarray(row["distortion"]),
        ).reshape(*depth.shape, 2)
        xyz = np.dstack([-xy * depth[..., None], depth]).transpose(2, 0, 1).copy()
        intrinsics = k.copy()
        intrinsics[:2, 2] -= [x0, y0]
        intrinsics[:2] /= [[x1 - x0], [y1 - y0]]
        maps[sha256(view["rgba"].tobytes()).digest()] = (
            xyz,
            intrinsics.astype(np.float32),
        )

    def compute_pointmap(rgba, pointmap=None):
        xyz, k = maps[sha256(rgba.tobytes()).digest()]
        rgb = np.ascontiguousarray(rgba[..., :3].transpose(2, 0, 1))
        return {
            "pointmap": torch.from_numpy(xyz).to(pipeline.device),
            "intrinsics": torch.from_numpy(k).to(pipeline.device),
            "pts_color": torch.from_numpy(rgb).float().div(255),
        }

    pipeline.compute_pointmap = compute_pointmap
    postprocess = pipeline.postprocess_slat_output

    def postprocess_with_grads(*args, **kwargs):
        from sam3d_objects.model.backbone.tdfy_dit.utils import render_utils
        from sam3d_objects.model.backbone.tdfy_dit.renderers import gaussian_render

        render_frames = render_utils.render_frames
        rasterize = gaussian_render.rasterization

        def with_gsplat(sample, extrinsics, intrinsics, options=None, **extra):
            extra.setdefault("verbose", False)
            with torch.no_grad():
                return render_frames(
                    sample,
                    extrinsics,
                    intrinsics,
                    {**(options or {}), "backend": "gsplat"},
                    **extra,
                )

        def with_batched_background(*r_args, **r_kwargs):
            background = r_kwargs.get("backgrounds")
            if background is not None and bool((background == 0).all()):
                # gsplat's implicit background is black and handles any output channel count.
                r_kwargs["backgrounds"] = None
            elif background is not None and background.ndim == 1:
                r_kwargs["backgrounds"] = background[None]
            return rasterize(*r_args, **r_kwargs)

        render_utils.render_frames = with_gsplat
        gaussian_render.rasterization = with_batched_background
        try:
            torch.cuda.empty_cache()
            # Atlas baking uses gradients even though generation itself does not.
            with torch.inference_mode(False), torch.enable_grad():
                return postprocess(*args, **kwargs)
        finally:
            render_utils.render_frames = render_frames
            gaussian_render.rasterization = rasterize

    pipeline.postprocess_slat_output = postprocess_with_grads
    run = pipeline.run
    accepted = set(inspect.signature(run).parameters)

    def run_compat(*args, **kwargs):
        # These parameters were added by the project's local third-party edits.
        # The pinned public upstream exposes the same stages with its own defaults.
        fixed_settings = {"simplify": 0.95, "texture_size": 1024, "fill_holes": False}
        for name, value in fixed_settings.items():
            if name not in accepted and kwargs.get(name, value) != value:
                raise ValueError(
                    f"Pinned SAM3D requires {name}={value} for external depth"
                )
        for name in ("simplify", "fill_holes", "fill_holes_max_size", "texture_size"):
            if name not in accepted:
                kwargs.pop(name, None)
        return run(*args, **kwargs)

    pipeline.run = run_compat
    return pipeline, cfg
