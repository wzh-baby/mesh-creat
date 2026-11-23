#!/usr/bin/env python3
"""Assemble the closed cabinet topology with colours from whole SAM3D."""

import argparse
from pathlib import Path

import numpy as np
import trimesh

from hybrid_surface import SourceSurface


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--whole", type=Path, required=True)
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source_scene = trimesh.load_scene(args.whole, process=False)
    source = SourceSurface(source_scene.dump())
    structure = trimesh.load_scene(args.structure, process=False)
    scale = np.array(
        [[0.48, 0.0, 0.0, 0.0],
         [0.0, 0.0, -0.48, 0.0],
         [0.0, 0.48, 0.0, 0.0],
         [0.0, 0.0, 0.0, 1.0]], dtype=float
    )

    for node in structure.graph.nodes_geometry:
        transform, key = structure.graph.get(node, frame_from="world")
        geometry = structure.geometry[key]
        world = trimesh.transform_points(geometry.vertices, transform)
        colours = np.clip(np.rint(source.project(trimesh.transform_points(world, scale)) * 255), 0, 255)
        geometry.visual.vertex_colors = colours.astype(np.uint8)

    structure.apply_transform(scale)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    structure.export(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
