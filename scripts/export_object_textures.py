#!/usr/bin/env python3
"""Deliver standalone base-color PNGs and index the corresponding UV meshes."""

import argparse
import json
import os
import struct
import tempfile
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path


def uri_path(root, name):
    """Interpret local, packaged asset references relative to the URDF."""
    if not name or "://" in name:
        return None
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Texture delivery requires a packaged asset: {name}")
    return path


def visual_sources(urdf):
    """Find visual models and URDF-bound images, without loading collisions."""
    root = urdf.parent.resolve()
    robot = ET.parse(urdf).getroot()
    named = {
        m.get("name"): m.find("texture")
        for m in robot.findall("material")
        if m.get("name")
    }
    for link in robot.findall("link"):
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            path = uri_path(root, mesh.get("filename"))
            if path is None:
                continue
            material = visual.find("material")
            binding = None
            if material is not None:
                binding = material.find("texture")
                if binding is None:
                    binding = named.get(material.get("name"))
            image = (
                uri_path(root, binding.get("filename")) if binding is not None else None
            )
            yield path, image


def has_texture_candidates(urdf):
    """Avoid spawning the texture runtime for procedural assets with solid colors."""
    for path, image in visual_sources(urdf):
        if image or path.suffix.lower() in {".glb", ".gltf"}:
            return True
        if path.suffix.lower() == ".obj" and path.is_file():
            with path.open("rb") as stream:
                if any(line.lstrip().startswith(b"mtllib ") for line in stream):
                    return True
    return False


def glb_animation_hook(path):
    """Carry the original rigid-node animation data into the UV export."""
    if path.suffix.lower() != ".glb":
        return None
    import numpy as np
    from trimesh.exchange.gltf import _data_append

    data = path.read_bytes()
    json_length = struct.unpack_from("<I", data, 12)[0]
    source = json.loads(data[20 : 20 + json_length])
    if not source.get("animations"):
        return None
    binary = memoryview(data)[28 + json_length :]

    def attach(buffers, target):
        nodes = {node.get("name"): index for index, node in enumerate(target["nodes"])}
        remap = {}

        def copy_accessor(index):
            if index not in remap:
                acc = source["accessors"][index]
                view = source["bufferViews"][acc["bufferView"]]
                kind = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[acc["type"]]
                if (
                    acc["componentType"] != 5126
                    or "sparse" in acc
                    or view["buffer"] != 0
                ):
                    raise ValueError("Unsupported rigid animation accessor")
                start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
                values = np.ndarray(
                    (acc["count"], kind),
                    dtype="<f4",
                    buffer=binary,
                    offset=start,
                    strides=(view.get("byteStride", 4 * kind), 4),
                ).copy()
                description = {
                    key: value
                    for key, value in acc.items()
                    if key not in ("bufferView", "byteOffset")
                }
                remap[index] = _data_append(
                    target["accessors"], buffers, description, values
                )
            return remap[index]

        clips = deepcopy(source["animations"])
        for clip in clips:
            for channel in clip["channels"]:
                endpoint = channel["target"]
                if endpoint["path"] not in {"translation", "rotation", "scale"}:
                    raise ValueError(
                        "Only rigid-node GLB animation can be preserved by UV baking"
                    )
                original = source["nodes"][endpoint["node"]]
                endpoint["node"] = nodes[original["name"]]
                node = target["nodes"][endpoint["node"]]
                node.pop("matrix", None)
                for key in ("translation", "rotation", "scale"):
                    if key in original:
                        node[key] = original[key]
            for sample in clip["samplers"]:
                sample["input"] = copy_accessor(sample["input"])
                sample["output"] = copy_accessor(sample["output"])
        target["animations"] = clips

    return attach


def export_textures(source, output):
    from hashlib import sha256

    import trimesh
    from PIL import Image

    source = source.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if source.suffix.lower() == ".urdf":
        inputs = list(dict.fromkeys(visual_sources(source)))
    else:
        inputs = [(source, None)]
    maps = {}
    entries = []

    def register(image, model, nodes, method):
        pixels = image.convert(
            "RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB"
        )
        key = (pixels.mode, pixels.size, sha256(pixels.tobytes()).hexdigest())
        if key not in maps:
            name = f"basecolor_{len(maps) + 1:02d}.png"
            maps[key] = name
            pixels.save(output / name)
        entries.append(
            {
                "file": maps[key],
                "size_px": list(pixels.size),
                "uv_mesh": os.path.relpath(model, output),
                "mesh_nodes": nodes,
                "source": method,
            }
        )

    for model, binding in inputs:
        if model.suffix.lower() not in {
            ".glb",
            ".gltf",
            ".obj",
            ".ply",
            ".stl",
            ".off",
        }:
            continue
        # File references have already been checked by the asset exporter.
        scene = trimesh.load_scene(model, process=False)
        nodes_with_uv = []
        colored = []
        for name in scene.graph.nodes_geometry:
            _, key = scene.graph[name]
            mesh = scene.geometry[key]
            if mesh.visual.kind == "vertex":
                colored.append(key)
                continue
            uv = getattr(mesh.visual, "uv", None)
            if uv is None or len(uv) != len(mesh.vertices):
                continue
            nodes_with_uv.append(name)
            material = mesh.visual.material
            image = getattr(material, "baseColorTexture", None)
            if image is None:
                image = getattr(material, "image", None)
            if binding is None and image is not None:
                register(image, model, [name], "mesh material")
        if binding is not None:
            if not nodes_with_uv:
                raise ValueError(f"URDF texture has no corresponding UV mesh: {model}")
            with Image.open(binding) as image:
                register(image, model, nodes_with_uv, "URDF material")
        if colored and source.suffix.lower() != ".urdf":
            from export_episode424_textures import bake_group

            destination = output / "mesh_textured.glb"
            # Bake with new UVs in a separate GLB, leaving the input unchanged.
            # Existing textured primitives in mixed models retain their UVs.
            with tempfile.TemporaryDirectory() as tmp:
                baked = Path(tmp) / "vertex_color.png"
                bake_group(scene, sorted(set(colored)), baked)
                baked_nodes = [
                    name
                    for name in scene.graph.nodes_geometry
                    if scene.graph[name][1] in colored
                ]
                with Image.open(baked) as image:
                    register(image, destination, baked_nodes, "baked vertex color")
            destination.write_bytes(
                scene.export(
                    file_type="glb", buffer_postprocessor=glb_animation_hook(model)
                )
            )
    report = {
        "status": "exported" if entries else "no_basecolor_texture",
        "maps": entries,
    }
    (output / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_textures(args.source, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
