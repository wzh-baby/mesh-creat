"""Evaluate an independently reconstructed mesh against a reference; never deform it.
Similarity registration is evaluation-only, and cannot establish metric accuracy.
"""

import argparse, json, itertools
from pathlib import Path
import numpy as np, trimesh, open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize

p = argparse.ArgumentParser()
p.add_argument("reconstructed", type=Path)
p.add_argument("reference", type=Path)
p.add_argument("output", type=Path)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
np.random.seed(42)
o3d.utility.random.seed(42)
src = trimesh.load(a.reconstructed, force="mesh", process=False)
ref = trimesh.load(a.reference, force="mesh", process=False)
x, _ = trimesh.sample.sample_surface(src, 16000)
y, _ = trimesh.sample.sample_surface(ref, 16000)


def pca(q):
    c = q.mean(0)
    _, B = np.linalg.eigh(np.cov((q - c).T))
    B = B[:, ::-1]
    if np.linalg.det(B) < 0:
        B[:, -1] *= -1
    return c, B


cx, Bx = pca(x)
cy, By = pca(y)
diag = np.linalg.norm(ref.extents)
tree = cKDTree(y)
# Initial scale from centered surface RMS; shape differences remain in the scores.
s0 = np.sqrt(np.mean(np.sum((y - cy) ** 2, 1)) / np.mean(np.sum((x - cx) ** 2, 1)))
pcx = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(x * s0))
pcy = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(y))
coarse = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product([-1, 1], repeat=3):
        Q = np.eye(3)[:, perm] @ np.diag(signs)
        if np.linalg.det(Q) < 0:
            continue
        R = By @ Q @ Bx.T
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = cy - R @ (cx * s0)
        score = tree.query((x[::4] * s0) @ R.T + T[:3, 3])[0].mean()
        coarse.append((score, T))
best = None
for _, T in sorted(coarse, key=lambda q: q[0])[:6]:
    r = o3d.pipelines.registration.registration_icp(
        pcx,
        pcy,
        diag * 0.2,
        T,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(True),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100),
    )
    M = r.transformation.copy()
    M[:3, :3] *= s0
    xx = trimesh.transform_points(x, M)
    score = (tree.query(xx)[0].mean() + cKDTree(xx).query(y)[0].mean()) / 2
    if best is None or score < best[0]:
        best = (score, M)
# Refine with a symmetric objective: one-sided similarity ICP can shrink a
# thin object onto its thickest component and discard extremities.
xs = (x[::4] - cx) / diag
ys = (y[::4] - cy) / diag
xt = cKDTree(xs)
yt = cKDTree(ys)


def sym(parameters):
    R = Rotation.from_rotvec(parameters[:3]).as_matrix()
    t = parameters[3:6]
    s = np.exp(parameters[6])
    xx = xs @ R.T * s + t
    return 0.5 * (yt.query(xx)[0].mean() + xt.query((ys - t) @ R / s)[0].mean() * s)


seeds = []
for _, T in coarse:
    R = T[:3, :3]
    params = np.r_[Rotation.from_matrix(R).as_rotvec(), np.zeros(3), np.log(s0)]
    seeds.append((sym(params), params))
M = best[1]
ss = np.cbrt(np.linalg.det(M[:3, :3]))
RR = M[:3, :3] / ss
tt = (RR @ (cx * ss) + M[:3, 3] - cy) / diag
params = np.r_[Rotation.from_matrix(RR).as_rotvec(), tt, np.log(ss)]
seeds.append((sym(params), params))
optimal = min(seeds, key=lambda q: q[0])
for _, params in sorted(seeds, key=lambda q: q[0])[:3]:
    result = minimize(
        sym,
        params,
        method="Powell",
        bounds=[(-np.pi * 2, np.pi * 2)] * 3
        + [(-0.3, 0.3)] * 3
        + [(np.log(s0 * 0.5), np.log(s0 * 2))],
        options={"maxiter": 45, "xtol": 1e-5, "ftol": 1e-6},
    )
    if result.fun < optimal[0]:
        optimal = (result.fun, result.x)
params = optimal[1]
RR = Rotation.from_rotvec(params[:3]).as_matrix()
ss = np.exp(params[6])
M = np.eye(4)
M[:3, :3] = ss * RR
M[:3, 3] = cy + params[3:6] * diag - RR @ (cx * ss)
aligned = src.copy()
aligned.apply_transform(M)
aligned.export(a.output / "reconstruction_aligned.glb")
ref.export(a.output / "reference.glb")
scale = float(np.cbrt(np.linalg.det(M[:3, :3])))


def distance(points, mesh):
    om = o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(mesh.vertices),
            o3d.utility.Vector3iVector(mesh.faces),
        )
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(om)
    return scene.compute_distance(
        o3d.core.Tensor(np.asarray(points, dtype=np.float32))
    ).numpy()


xx, _ = trimesh.sample.sample_surface(aligned, 50000)
yy, _ = trimesh.sample.sample_surface(ref, 50000)
dx = distance(xx, ref)
dy = distance(yy, aligned)


def stats(d):
    return {
        "mean_percent_reference_diagonal": float(d.mean() / diag * 100),
        "median_percent_reference_diagonal": float(np.median(d) / diag * 100),
        "p95_percent_reference_diagonal": float(np.percentile(d, 95) / diag * 100),
        "mean_reference_units": float(d.mean()),
    }


scores = {}
for threshold in [0.005, 0.01, 0.02]:
    precision = float(np.mean(dx < threshold * diag))
    recall = float(np.mean(dy < threshold * diag))
    scores[str(threshold)] = {
        "precision": precision,
        "recall": recall,
        "fscore": 2 * precision * recall / max(precision + recall, 1e-12),
    }
# Rigid-only comparison retains the independent reconstruction scale.
rigid = M.copy()
rigid[:3, :3] /= scale
rigid[:3, 3] = cy - rigid[:3, :3] @ cx
xr = trimesh.transform_points(x, rigid)
rigid_src = src.copy()
rigid_src.apply_transform(rigid)
rigid_d = (distance(xr, ref).mean() + distance(y, rigid_src).mean()) / 2
report = {
    "reconstruction": str(a.reconstructed.resolve()),
    "reference": str(a.reference.resolve()),
    "reference_units": "not declared in OBJ; apparent meter scale, unverified",
    "registration": "24 PCA orientations; six similarity ICP starts then three symmetric-distance Powell starts; rotation, translation and one uniform scale only; evaluation-only",
    "reconstruction_to_reference": M.tolist(),
    "uniform_scale_reconstruction_to_reference": scale,
    "reconstructed_scale_ratio_to_reference": 1 / scale,
    "reference_aabb_extents_native": ref.extents.tolist(),
    "aligned_reconstruction_extents_reference_axes": aligned.extents.tolist(),
    "reference_diagonal_native": float(diag),
    "symmetric_mean_surface_distance_percent_diagonal": float(
        (dx.mean() + dy.mean()) / 2 / diag * 100
    ),
    "reconstruction_to_reference_distance": stats(dx),
    "reference_to_reconstruction_distance": stats(dy),
    "fscore_by_diagonal_fraction": scores,
    "rigid_only_symmetric_mean_percent_diagonal": float(rigid_d / diag * 100),
    "sample_count_per_surface": 50000,
    "reference_used_for_reconstruction": False,
    "comparison_scope": "full surfaces including unseen and inner surfaces; reference is a supplied scan, not independently certified ground truth",
}
(a.output / "metrics.json").write_text(json.dumps(report, indent=2))
np.savez_compressed(
    a.output / "surface_errors.npz",
    reconstructed_points=xx,
    reference_points=yy,
    reconstructed_to_reference=dx,
    reference_to_reconstructed=dy,
)
# Colorized geometric errors on the original vertices, capped at 3% diagonal.
v_err = distance(aligned.vertices, ref)
heat = aligned.copy()
f = np.clip(v_err / (0.03 * diag), 0, 1)
heat.visual = trimesh.visual.ColorVisuals(
    mesh=heat,
    vertex_colors=np.c_[
        255 * f, 200 * (1 - f), 255 * (1 - f), np.ones(len(f)) * 255
    ].astype(np.uint8),
)
heat.export(a.output / "error_heatmap.glb")
print(json.dumps(report), flush=True)
