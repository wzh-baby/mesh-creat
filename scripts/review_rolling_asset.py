"""Render the delivered MJCF under gravity, including passive caster response to a chassis push."""

import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
import trimesh
from photo_bake import raster


def review(folder, output):
    output.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(folder / "asset.xml"))
    model.vis.headlight.ambient[:] = 0.58
    model.vis.headlight.diffuse[:] = 0.55
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, 600)
    camera = mujoco.MjvCamera()
    camera.distance = 1.72
    camera.elevation = -18

    def render(angle, height):
        camera.azimuth = angle
        camera.lookat[:] = [*data.qpos[:2], height]
        renderer.update_scene(data, camera)
        return cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

    with mujoco.Renderer(model, 480, 480) as renderer:
        photos = [render(angle, 0.47) for angle in (193, 253, 20)]
        cv2.imwrite(str(output / "preview.jpg"), np.hstack(photos))
        movie = cv2.VideoWriter(
            str(output / "motion.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (480, 480)
        )
        if not movie.isOpened():
            raise IOError("Cannot encode MP4 review")
        try:
            seat = (
                model.joint("upper_swivel")
                if "upper_swivel" in [model.joint(i).name for i in range(model.njnt)]
                else None
            )
            for frame in range(175):
                # First rotate the upper assembly, then apply a force only to the free chassis.
                for _ in range(20):
                    if seat is not None:
                        data.qfrc_applied[seat.dofadr[0]] = (
                            np.clip((2.8 - data.qvel[seat.dofadr[0]]) * 0.65, -2, 2)
                            if frame < 100
                            else 0.0
                        )
                    data.xfrc_applied[model.body("base").id, :2] = (
                        model.body_mass.sum() * np.array([1.4, 0.55])
                        if 105 <= frame < 135
                        else 0.0
                    )
                    mujoco.mj_step(model, data)
                img = render(193, 0.47)
                text = (
                    "Seat swivel"
                    if frame < 100
                    else ("Push on base" if 105 <= frame < 135 else "Free rolling")
                )
                cv2.putText(
                    img,
                    text,
                    (14, 31),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                movie.write(img)
        finally:
            movie.release()


def photo_view(scene, pose, K, shape):
    """Render a GLB at a registered video pose, including real gaps in the geometry."""
    transform = pose @ trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    image = np.full((*shape, 3), 195, np.uint8)
    depth = np.full(shape, np.inf)
    for node in scene.graph.nodes_geometry:
        local, name = scene.graph[node]
        mesh = scene.geometry[name]
        mat = transform @ local
        xyz = trimesh.transform_points(mesh.vertices, mat)
        projected = xyz @ K.T
        ids, z, weights = raster(
            projected[:, :2] / projected[:, 2:], xyz[:, 2], mesh.faces, shape
        )
        hit = (ids >= 0) & (z < depth)
        faces = ids[hit]
        if not len(faces):
            continue
        depth[hit] = z[hit]
        if mesh.visual.kind == "texture":
            texture = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"))
            uv = np.einsum(
                "ij,ijk->ik", weights[hit], mesh.visual.uv[mesh.faces[faces]]
            )
            x, y = (
                np.rint(np.clip(uv, 0, 1) * (np.array(texture.shape[1::-1]) - 1))
                .astype(int)
                .T
            )
            color = texture[-1 - y, x].astype(float)
        else:
            color = mesh.visual.face_colors[faces, :3].astype(float)
        normals = mesh.face_normals[faces] @ mat[:3, :3].T
        illumination = np.abs(normals @ np.array([-0.2, -0.45, -0.87]))
        image[hit] = np.clip(color * (0.85 + 0.3 * illumination[:, None]), 0, 255)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def compare_photos(folder, output, frames, previous):
    recording = folder.parent
    poses = json.loads((folder / "visual_fit.json").read_text())["camera_from_asset"]
    cameras = json.loads((recording / "cameras/cameras.json").read_text())["views"]
    assets = [("Previous", previous)] if previous else []
    assets.append(("Revised", folder / "asset.glb"))
    scenes = [
        (label, trimesh.load(path, force="scene", process=False))
        for label, path in assets
    ]
    rows = []
    for frame in frames:
        name = f"{frame:06}.jpg"
        photo = cv2.imread(str(recording / "frames" / name))
        mask = cv2.imread(str(recording / "masks" / f"{frame:06}.png"), 0)
        if photo is None or mask is None or not mask.any():
            raise ValueError(f"Missing source photograph or mask for frame {frame}")
        yy, xx = np.nonzero(mask)
        margin = round(0.025 * photo.shape[0])
        x0, x1 = max(0, xx.min() - margin), min(photo.shape[1], xx.max() + margin + 1)
        y0, y1 = max(0, yy.min() - margin), min(photo.shape[0], yy.max() + margin + 1)
        images = [("Video", photo)]
        for label, scene in scenes:
            images.append(
                (
                    label,
                    photo_view(
                        scene,
                        np.array(poses[str(frame)]),
                        np.array(cameras[name]["K"]),
                        mask.shape,
                    ),
                )
            )
        tiles = []
        for label, image in images:
            crop = image[y0:y1, x0:x1]
            scale = min(328 / crop.shape[1], 324 / crop.shape[0])
            resized = cv2.resize(
                crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
            tile = np.full((354, 340, 3), 238, np.uint8)
            height, width = resized.shape[:2]
            x = (340 - width) // 2
            tile[27 : 27 + height, x : x + width] = resized
            cv2.putText(
                tile,
                f"{label}   /   {frame}",
                (12, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (45, 45, 45),
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(output / "appearance-comparison.jpg"), np.vstack(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("asset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--photo-frames", nargs="+", type=int)
    parser.add_argument("--previous-glb", type=Path)
    args = parser.parse_args()
    review(args.asset, args.output)
    if args.photo_frames:
        compare_photos(args.asset, args.output, args.photo_frames, args.previous_glb)
