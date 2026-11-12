"""Fit a SAM3D candidate similarity transform with synchronized camera masks."""

import argparse, json
from pathlib import Path
import cv2, numpy as np, torch, trimesh
from PIL import Image
from scipy.spatial.transform import Rotation
from pytorch3d.transforms import (
    quaternion_to_matrix,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    MeshRasterizer,
    RasterizationSettings,
    SoftSilhouetteShader,
    BlendParams,
)
from pytorch3d.utils import cameras_from_opencv_projection
from check_camera_frames import camera
from mesh_validation import mask_path


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--main-camera", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--initial", type=Path)
    p.add_argument("--fixed-scale", type=float)
    p.add_argument("--search-yaw", action="store_true")
    p.add_argument("--depth-roots", nargs="*", default=["depth_search/stereo_v2"])
    p.add_argument("--fit-cameras", nargs=2, default=["RGBD_0_color", "RGBD_1_color"])
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    cal = json.loads((a.base / "calibration.json").read_text())
    cam_to_ref = json.loads(
        (a.base / "cross_camera_calibration/camera_to_RGBD0.json").read_text()
    )
    full = trimesh.load(a.model / "mesh.glb", force="mesh", process=False)
    # Simplification changes only the optimization surrogate; export retains original geometry.
    import open3d as o3d

    raw = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(full.vertices),
        o3d.utility.Vector3iVector(full.faces),
    )
    simple = raw.simplify_quadric_decimation(18000)
    vertices = torch.tensor(
        np.asarray(simple.vertices), dtype=torch.float32, device="cuda"
    )
    faces = torch.tensor(np.asarray(simple.triangles), dtype=torch.int64, device="cuda")
    views = []
    norms = []
    reference_height = None
    indices = {}
    timestamps = lambda s: np.loadtxt(
        a.base / "timestamps" / f"{s}.csv",
        delimiter=",",
        skiprows=1,
        dtype=np.int64,
        ndmin=2,
    )[:, 1]
    time = timestamps("RGBD_0_color")[a.frame]
    for i, s in enumerate(a.fit_cameras):
        K, D, _ = camera(cal, s)
        T = np.linalg.inv(np.array(cam_to_ref[s]))
        ts = timestamps(s)
        index = int(np.argmin(abs(ts - time)))
        indices[s] = index
        if abs(int(ts[index]) - int(time)) > 20:
            raise ValueError(f"No synchronized frame for {s}")
        path = mask_path(a.base, s, index)
        if (
            index == 0
            and (seed := a.base / f"seed_review_v1/{s}_000000/mask.png").exists()
        ):
            path = seed
        if path is None:
            raise ValueError(f"Mask missing for {s} frame {index}")
        mask = np.asarray(Image.open(path)) > 127
        if not mask.any():
            raise ValueError(f"Empty mask for {s} frame {index}")
        if i == 0:
            reference_height = np.ptp(np.flatnonzero(mask.any(axis=1)))
        u = cv2.undistort(mask.astype(np.float32), K, D) > 0.5
        yy, xx = np.where(u)
        center = np.array([xx.mean(), yy.mean()])
        norms.append(cv2.undistortPoints(center[None, None, :], K, np.zeros(5))[0, 0])
        side = max(np.ptp(xx), np.ptp(yy)) * 1.65
        left, top = center - side / 2
        size = 320
        factor = size / side
        A = np.array(
            [[factor, 0, -left * factor], [0, factor, -top * factor]], np.float32
        )
        target = cv2.warpAffine(
            u.astype(np.float32), A, (size, size), flags=cv2.INTER_NEAREST
        )
        Kc = K.copy()
        Kc[0, :] *= factor
        Kc[1, :] *= factor
        Kc[0, 2] -= left * factor
        Kc[1, 2] -= top * factor
        c = cameras_from_opencv_projection(
            torch.tensor(T[None, :3, :3], dtype=torch.float32, device="cuda"),
            torch.tensor(T[None, :3, 3], dtype=torch.float32, device="cuda"),
            torch.tensor(Kc[None], dtype=torch.float32, device="cuda"),
            torch.tensor([[size, size]], dtype=torch.float32, device="cuda"),
        )
        raster = MeshRasterizer(
            cameras=c,
            raster_settings=RasterizationSettings(
                image_size=size,
                blur_radius=0.0006,
                faces_per_pixel=12,
                bin_size=32,
                max_faces_per_bin=20000,
                perspective_correct=True,
            ),
        )
        shader = SoftSilhouetteShader(
            blend_params=BlendParams(sigma=0.0001, gamma=0.0001)
        )
        paths = [
            a.base / root / s.removesuffix("_color") / f"frame_{index:06}.npz"
            for root in a.depth_roots
        ]
        rawdepth = next((path for path in paths if path.exists()), None)
        depth = None
        if rawdepth is not None:
            z = np.load(rawdepth)["color_depth"]
            z = cv2.undistort(z, K, D)
            depth = torch.tensor(
                cv2.warpAffine(z, A, (size, size), flags=cv2.INTER_NEAREST),
                device="cuda",
            )
        views.append((raster, shader, torch.tensor(target, device="cuda"), depth))
    if a.initial:
        prior = json.loads(a.initial.read_text())
        R = np.array(prior["object_to_RGBD0"])[:3, :3]
        t = np.array(prior["object_to_RGBD0"])[:3, 3]
        scale = prior["scale_m_per_canonical_unit"]
    else:
        pred = np.load(a.model / "prediction_arrays.npz")
        Rraw = quaternion_to_matrix(torch.tensor(pred["rotation"])).numpy()[0]
        ZtoY = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])
        Rcv = np.diag([-1, -1, 1]) @ Rraw.T @ ZtoY
        R = np.array(cam_to_ref[a.main_camera])[:3, :3] @ Rcv
        P0, P1 = [np.linalg.inv(np.array(cam_to_ref[s]))[:3] for s in a.fit_cameras]
        h = cv2.triangulatePoints(P0, P1, norms[0][:, None], norms[1][:, None])[:, 0]
        t = h[:3] / h[3]
        K, _, _ = camera(cal, a.fit_cameras[0])
        extent = np.ptp(full.vertices @ R.T @ P0[:3, :3].T, axis=0)
        scale = reference_height * (P0[:, :3] @ t + P0[:, 3])[2] / K[1, 1] / extent[1]
        # Mask centroids are projected surface centroids, not the canonical origin.
        t -= full.vertices.mean(0) @ R.T * scale
    if not (np.isfinite(R).all() and np.isfinite(t).all() and 0 < scale < np.inf):
        raise ValueError(
            "Pose initialization failed; check fitting masks and calibration or supply --initial"
        )
    if not a.initial or a.search_yaw:
        centroid = full.vertices.mean(0) @ R.T * scale + t
        coarse = []
        with torch.no_grad():
            for yaw in range(0, 360, 30):
                candidate_R = (
                    R @ Rotation.from_euler("y", yaw, degrees=True).as_matrix()
                )
                for factor in [1.0] if a.fixed_scale else [0.75, 1.0, 1.25]:
                    candidate_scale = (a.fixed_scale or scale) * factor
                    candidate_t = (
                        centroid
                        - full.vertices.mean(0) @ candidate_R.T * candidate_scale
                    )
                    v = (vertices * candidate_scale) @ torch.tensor(
                        candidate_R.T, dtype=torch.float32, device="cuda"
                    ) + torch.tensor(candidate_t, dtype=torch.float32, device="cuda")
                    model = Meshes(verts=[v], faces=[faces])
                    cost = 0
                    for raster, shader, target, depth in views:
                        alpha = shader(raster(model), model)[0, :, :, 3]
                        cost += float(
                            1
                            - (alpha * target).sum()
                            / (alpha + target - alpha * target).sum().clamp_min(1)
                        )
                    coarse.append((cost, candidate_R, candidate_t, candidate_scale))
        _, R, t, scale = min(coarse, key=lambda c: c[0])
        print("coarse_best", min(c[0] for c in coarse), scale, flush=True)
    r6 = torch.nn.Parameter(
        matrix_to_rotation_6d(torch.tensor(R, dtype=torch.float32, device="cuda"))
    )
    trans = torch.nn.Parameter(torch.tensor(t, dtype=torch.float32, device="cuda"))
    logscale = torch.nn.Parameter(
        torch.tensor(
            np.log(a.fixed_scale or scale), dtype=torch.float32, device="cuda"
        ),
        requires_grad=a.fixed_scale is None,
    )
    optimizer = torch.optim.Adam(
        [
            {"params": [r6], "lr": 0.002},
            {"params": [trans], "lr": 0.0006},
            {"params": [logscale], "lr": 0.002},
        ]
    )
    best = None
    history = []
    for step in range(a.steps):
        optimizer.zero_grad()
        rot = rotation_6d_to_matrix(r6)
        v = (vertices * logscale.exp()) @ rot.T + trans
        model = Meshes(verts=[v], faces=[faces])
        loss = torch.zeros((), device="cuda")
        scores = []
        for raster, shader, target, depth in views:
            fragments = raster(model)
            alpha = shader(fragments, model)[0, :, :, 3]
            intersection = (alpha * target).sum()
            union = (alpha + target - alpha * target).sum()
            sil = 1 - intersection / union.clamp_min(1)
            loss = loss + sil
            scores.append(float(1 - sil.detach()))
            if depth is not None:
                z = fragments.zbuf[0, :, :, 0]
                valid = (depth > 0.2) & (depth < 3) & (target > 0.5) & (z > 0)
                if valid.sum() > 100:
                    dz = (z[valid] - depth[valid]) / 0.03
                    loss = loss + 0.005 * (torch.sqrt(1 + dz * dz) - 1).mean()
        value = float(loss.detach())
        if np.isfinite(value) and (best is None or value < best[0]):
            best = (
                value,
                rot.detach().cpu().numpy(),
                trans.detach().cpu().numpy(),
                float(logscale.exp().detach()),
            )
        loss.backward()
        optimizer.step()
        if step == int(a.steps * 0.65):
            for g in optimizer.param_groups:
                g["lr"] *= 0.3
        if step % 30 == 0:
            record = {
                "step": step,
                "loss": value,
                "soft_iou": scores,
                "scale": float(logscale.exp().detach()),
            }
            history.append(record)
            print(record, flush=True)
    if best is None:
        raise ValueError("Pose fitting produced no finite solution")
    cost, R, t, scale = best
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    result = {
        "object_to_RGBD0": T.tolist(),
        "scale_m_per_canonical_unit": scale,
        "frame": a.frame,
        "fit_loss": cost,
        "model_source": str(a.model.resolve()),
        "geometry": "original SAM3D mesh; no vertex deformation",
        "depth_policy": "weak robust constraints from original uncorrected stereo estimates",
        "fit_views": a.fit_cameras,
        "fit_camera_frames": indices,
        "history": history,
        "metric_scale_certified": False,
    }
    (a.output / "pose.json").write_text(json.dumps(result, indent=2))
    metric = full.copy()
    metric.vertices *= scale
    metric.export(a.output / "mesh_metric.glb")
    print("POSE_DONE", scale, flush=True)


if __name__ == "__main__":
    main()
