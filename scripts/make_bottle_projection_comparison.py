#!/usr/bin/env python3
"""Create an RGBD-frame mesh projection and a textured collision preview."""

import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np
import trimesh
import torch
from PIL import Image
from pytorch3d.renderer import (
    AmbientLights,
    BlendParams,
    HardPhongShader,
    MeshRasterizer,
    MeshRenderer,
    RasterizationSettings,
    TexturesVertex,
)
from pytorch3d.structures import Meshes
from pytorch3d.utils import cameras_from_opencv_projection


def decode_first_frame(path: Path, output: Path) -> np.ndarray:
    with h5py.File(path, "r") as h5:
        blob = h5["dataset/observation/image/RGBD_0/color/data"][:].tobytes()
    video = output / "RGBD_0_color.mkv"
    video.write_bytes(blob)
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Cannot decode RGBD_0 color stream")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def bottle_mask(rgb: np.ndarray) -> np.ndarray:
    """Segment the isolated bottle in the first overhead frame."""
    h, w = rgb.shape[:2]
    mask = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)
    rect = (250, 425, 190, 115)
    mask[rect[1] : rect[1] + rect[3], rect[0] : rect[0] + rect[2]] = cv2.GC_PR_FGD
    # Small seed regions keep the red cap and pale bottle label as foreground.
    mask[452:503, 278:412] = cv2.GC_FGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(rgb, mask, rect, bgd, fgd, 8, cv2.GC_INIT_WITH_RECT)
    result = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
    # Keep the component containing the manually selected bottle center.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(result.astype(np.uint8))
    center_label = labels[477, 345]
    if center_label:
        result = labels == center_label
    return result


def projection(rgb: np.ndarray, body_path: Path, cap_path: Path, output: Path) -> None:
    h, w = rgb.shape[:2]
    body = trimesh.load(body_path, force="mesh", process=False)
    cap = trimesh.load(cap_path, force="mesh", process=False)
    meshes = [body, cap]
    vertices = np.concatenate([m.vertices for m in meshes], axis=0)
    faces = []
    offset = 0
    colors = []
    for m, color in zip(meshes, [(34, 151, 205), (205, 36, 28)]):
        faces.append(m.faces + offset)
        offset += len(m.vertices)
        colors.append(np.tile(np.asarray(color, dtype=np.float32) / 255.0, (len(m.vertices), 1)))
    faces = np.concatenate(faces, axis=0)
    colors = np.concatenate(colors, axis=0)
    # Lay the bottle on the table. Canonical +Y points toward the left in this frame.
    rotation = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=np.float32)
    scale = 0.92
    center_px = np.array([344.5, 477.5])
    depth = 1.10
    K = np.array([[644.8765, 0, 638.5479], [0, 644.9871, 369.1687], [0, 0, 1]], dtype=np.float32)
    rotated = scale * (vertices @ rotation.T)
    translation = np.array([0.0, 0.0, depth], dtype=np.float32)
    preliminary = rotated + translation
    uv0 = np.column_stack([
        K[0, 0] * preliminary[:, 0] / preliminary[:, 2] + K[0, 2],
        K[1, 1] * preliminary[:, 1] / preliminary[:, 2] + K[1, 2],
    ])
    delta_px = center_px - (uv0.min(0) + uv0.max(0)) / 2.0
    translation[:2] = [delta_px[0] * depth / K[0, 0], delta_px[1] * depth / K[1, 1]]
    camera_vertices = vertices @ rotation.T * scale + translation
    projected = np.column_stack(
        [K[0, 0] * camera_vertices[:, 0] / camera_vertices[:, 2] + K[0, 2],
         K[1, 1] * camera_vertices[:, 1] / camera_vertices[:, 2] + K[1, 2]]
    ).astype(np.float32)
    # Painter's algorithm gives a readable projection without replacing the RGB frame.
    render = rgb.copy().astype(np.float32)
    order = np.argsort(np.mean(camera_vertices[faces, 2], axis=1))[::-1]
    for index in order:
        poly = np.rint(projected[faces[index]]).astype(np.int32)
        if np.all((poly[:, 0] < 0) | (poly[:, 0] >= w) | (poly[:, 1] < 0) | (poly[:, 1] >= h)):
            continue
        color = np.rint(colors[faces[index]].mean(axis=0) * 255).astype(np.float32)
        patch = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(patch, poly, 255)
        visible = patch > 0
        render[visible] = 0.40 * render[visible] + 0.60 * color
    composite = render / 255.0
    # Outline observed mask in green and projected mesh in magenta.
    observed = bottle_mask(rgb)
    # Recompute the projected silhouette from the transformed mesh for the outline.
    projected_mask = np.zeros((h, w), dtype=np.uint8)
    for index in order:
        cv2.fillConvexPoly(projected_mask, np.rint(projected[faces[index]]).astype(np.int32), 255)
    for binary, color in [(observed, (0, 255, 70)), (projected_mask > 0, (255, 0, 230))]:
        contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(composite, contours, -1, np.asarray(color) / 255.0, 2)
    out = np.rint(composite * 255).astype(np.uint8)
    Image.fromarray(out).save(output / "projection_overlay_rgbd0_frame000000.jpg", quality=95)
    Image.fromarray((observed * 255).astype(np.uint8)).save(output / "projection_reference_mask.png")


def collision_preview(body_path: Path, cap_path: Path, output: Path) -> Path:
    body = trimesh.load(body_path, force="mesh", process=False)
    cap = trimesh.load(cap_path, force="mesh", process=False)
    vertices = np.concatenate([body.vertices, cap.vertices], axis=0)
    faces = np.concatenate([body.faces, cap.faces + len(body.vertices)], axis=0)
    colors = np.concatenate([
        np.tile([34, 151, 205, 255], (len(body.vertices), 1)),
        np.tile([205, 36, 28, 255], (len(cap.vertices), 1)),
    ], axis=0)
    scene = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors, process=False)
    glb = output / "collision_textured.glb"
    scene.export(glb)
    return glb


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", type=Path, required=True)
    p.add_argument("--body", type=Path, required=True)
    p.add_argument("--cap", type=Path, required=True)
    p.add_argument("--collision-body", type=Path, required=True)
    p.add_argument("--collision-cap", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rgb = decode_first_frame(a.hdf5, a.output)
    Image.fromarray(rgb).save(a.output / "original_rgbd0_frame000000.jpg", quality=95)
    projection(rgb, a.body, a.cap, a.output)
    collision_preview(a.collision_body, a.collision_cap, a.output)
    print(a.output / "projection_overlay_rgbd0_frame000000.jpg")
    print(a.output / "collision_textured.glb")


if __name__ == "__main__":
    main()
