"""Common calibrated rasterization and unmodified-depth comparison helpers."""

import json
from pathlib import Path
import cv2, numpy as np, torch, trimesh
from PIL import Image
from scipy.ndimage import distance_transform_edt, binary_erosion
from pytorch3d.structures import Meshes
from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
from pytorch3d.utils import cameras_from_opencv_projection
from check_camera_frames import camera, read_frame


def mask_path(base, stream, frame):
    # Explicit per-object context first; fallbacks read existing delivered runs.
    for root in [
        "masks",
        "segmentation_camera0_v2" if stream == "RGB_Camera0" else "masks",
        "segmentation_fixed_v1",
        "segmentation_v1",
    ]:
        p = base / root / stream / "masks" / f"{frame:06}.png"
        if p.exists():
            return p
    for root in ["seeds", "seed_review_v1"]:
        p = base / root / f"{stream}_{frame:06}" / "mask.png"
        if p.exists():
            return p
    return None


class Rasterizer:
    def __init__(self, mesh, scale=1):
        m = (
            trimesh.load(mesh, force="mesh", process=False)
            if isinstance(mesh, (str, Path))
            else mesh
        )
        self.vertices = torch.tensor(
            m.vertices * scale, dtype=torch.float32, device="cuda"
        )
        self.faces = torch.tensor(m.faces, dtype=torch.int64, device="cuda")
        self.maps = {}

    def render(self, K, D, size, object_to_camera):
        width, height = size
        T = np.asarray(object_to_camera)
        key = (tuple(K.flatten()), tuple(D.flatten()), width, height)
        if key not in self.maps:
            yy, xx = np.mgrid[:height, :width]
            xy = cv2.undistortPoints(
                np.stack([xx, yy], axis=-1).astype(np.float32).reshape(-1, 1, 2),
                K,
                D,
                P=K,
            ).reshape(height, width, 2)
            self.maps[key] = xy
        with torch.no_grad():
            R = torch.tensor(T[:3, :3], dtype=torch.float32, device="cuda")
            t = torch.tensor(T[:3, 3], dtype=torch.float32, device="cuda")
            model = Meshes(verts=[self.vertices @ R.T + t], faces=[self.faces])
            cam = cameras_from_opencv_projection(
                torch.eye(3, device="cuda")[None],
                torch.zeros((1, 3), device="cuda"),
                torch.tensor(K[None], dtype=torch.float32, device="cuda"),
                torch.tensor([[height, width]], dtype=torch.float32, device="cuda"),
            )
            raster = MeshRasterizer(
                cameras=cam,
                raster_settings=RasterizationSettings(
                    image_size=(height, width),
                    faces_per_pixel=1,
                    bin_size=128 if max(height, width) > 1400 else 64,
                    max_faces_per_bin=max(50000, len(self.faces) + 1),
                ),
            )
            z = raster(model).zbuf[0, :, :, 0].cpu().numpy()
        return cv2.remap(
            z,
            self.maps[key],
            None,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=-1,
        )


def metrics(mask, z, depth=None):
    pred = z > 0
    both = pred & mask
    union = pred | mask
    result = {
        "observed_pixels": int(mask.sum()),
        "predicted_pixels": int(pred.sum()),
        "silhouette_iou": float(both.sum() / max(1, union.sum())),
        "silhouette_precision": float(both.sum() / max(1, pred.sum())),
        "silhouette_recall": float(both.sum() / max(1, mask.sum())),
    }
    if mask.any() and pred.any():
        b0 = mask & ~binary_erosion(mask)
        b1 = pred & ~binary_erosion(pred)
        distances = np.r_[
            distance_transform_edt(~b0)[b1], distance_transform_edt(~b1)[b0]
        ]
        result.update(
            boundary_mean_px=float(np.mean(distances)),
            boundary_p95_px=float(np.percentile(distances, 95)),
        )
    if depth is None:
        result["depth_status"] = "not_available"
    else:
        valid = mask & np.isfinite(depth) & (depth > 0)
        joint = valid & pred
        result.update(
            depth_status="evaluated" if joint.any() else "no_valid_overlap",
            valid_observed_depth_pixels=int(valid.sum()),
            comparison_depth_pixels=int(joint.sum()),
            valid_depth_fraction_in_mask=float(valid.sum() / max(1, mask.sum())),
            comparison_fraction_of_valid_depth=float(joint.sum() / max(1, valid.sum())),
        )
        if joint.any():
            e = depth[joint] - z[joint]
            abs_e = np.abs(e)
            result.update(
                depth_median_abs_mm=float(np.median(abs_e) * 1000),
                depth_mean_abs_mm=float(np.mean(abs_e) * 1000),
                depth_p90_abs_mm=float(np.percentile(abs_e, 90) * 1000),
                depth_median_signed_mm=float(np.median(e) * 1000),
            )
    return result


def overlay(rgb, mask, z, label, out):
    rgb = rgb.copy()
    pred = z > 0
    for m, color in [(mask, (0, 255, 0)), (pred, (255, 0, 255))]:
        contours, _ = cv2.findContours(
            m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(rgb, contours, -1, color, 2)
    yy, xx = np.where(mask | pred)
    if len(xx):
        x0, x1 = max(0, xx.min() - 40), min(rgb.shape[1], xx.max() + 41)
        y0, y1 = max(0, yy.min() - 40), min(rgb.shape[0], yy.max() + 41)
        rgb = rgb[y0:y1, x0:x1]
    im = Image.fromarray(rgb)
    im.thumbnail((640, 480))
    canvas = Image.new("RGB", (640, 520), "#19212a")
    canvas.paste(im, ((640 - im.width) // 2, 40))
    from PIL import ImageDraw

    ImageDraw.Draw(canvas).text((8, 10), label, fill="white")
    canvas.save(out)
