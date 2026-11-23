"""Quality settings and validation for production SAM3D visual assets.

The reconstruction path intentionally requires the full visual export: mesh
post-processing, UV parametrization, texture baking, and a textured GLB.  A
vertex-color-only result is a valid debugging artifact, but it is not accepted
as a production asset by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class QualitySettings:
    mesh_postprocess: bool = True
    texture_baking: bool = True
    layout_postprocess: bool = False
    vertex_color: bool = False
    simplify: float = 0.85
    fill_holes: bool = True
    fill_holes_max_size: float = 0.04
    texture_size: int = 2048

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "QualitySettings":
        raw = config.get("quality", {})
        if not isinstance(raw, dict):
            raise ValueError("quality must be an object")
        values = {field: raw.get(field, getattr(cls, field)) for field in cls.__dataclass_fields__}
        values["simplify"] = float(values["simplify"])
        values["fill_holes_max_size"] = float(values["fill_holes_max_size"])
        values["texture_size"] = int(values["texture_size"])
        for field in ("mesh_postprocess", "texture_baking", "layout_postprocess", "vertex_color", "fill_holes"):
            if type(values[field]) is not bool:
                raise ValueError(f"quality.{field} must be boolean")
        if not 0 <= values["simplify"] < 1:
            raise ValueError("quality.simplify must be in [0, 1)")
        if values["fill_holes_max_size"] <= 0:
            raise ValueError("quality.fill_holes_max_size must be positive")
        if values["texture_size"] < 512 or values["texture_size"] & (values["texture_size"] - 1):
            raise ValueError("quality.texture_size must be a power of two >= 512")
        if not values["mesh_postprocess"] or not values["texture_baking"] or values["vertex_color"]:
            raise ValueError(
                "production SAM3D requires mesh_postprocess=true, texture_baking=true, vertex_color=false"
            )
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        return {
            "mesh_postprocess": self.mesh_postprocess,
            "texture_baking": self.texture_baking,
            "layout_postprocess": self.layout_postprocess,
            "vertex_color": self.vertex_color,
            "simplify": self.simplify,
            "fill_holes": self.fill_holes,
            "fill_holes_max_size": self.fill_holes_max_size,
            "texture_size": self.texture_size,
        }


def _texture_image(mesh):
    material = getattr(mesh.visual, "material", None)
    if material is None:
        return None
    image = getattr(material, "baseColorTexture", None)
    if image is None:
        image = getattr(material, "image", None)
    return image


def validate_textured_mesh(mesh, *, texture_size: int) -> dict[str, Any]:
    """Return a strict validation report, raising on a production failure."""
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    errors: list[str] = []
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        errors.append("mesh has no 3D vertices")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        errors.append("mesh has no triangular faces")
    if not np.isfinite(vertices).all():
        errors.append("mesh vertices contain nonfinite values")
    if len(faces) < 1000:
        errors.append(f"mesh has too few faces ({len(faces)})")
    bounds = np.asarray(mesh.bounds, dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        errors.append("mesh bounds are invalid")
    uv = getattr(mesh.visual, "uv", None)
    if getattr(mesh.visual, "kind", None) != "texture" or uv is None or len(uv) != len(vertices):
        errors.append("mesh has no complete UV texture visual")
    image = _texture_image(mesh)
    image_size = None
    if image is None:
        errors.append("mesh has no base-color texture")
    else:
        image_size = list(getattr(image, "size", ()))
        if image_size != [texture_size, texture_size]:
            errors.append(f"texture size is {image_size}, expected {[texture_size, texture_size]}")
    try:
        watertight = bool(mesh.is_watertight)
    except Exception:
        watertight = False
    warnings: list[str] = []
    if not watertight:
        # Some SAM3D reconstructions intentionally preserve thin/open surfaces
        # (for example drawer gaps). Keep this visible in the gate report while
        # allowing textured geometry to be exported.
        warnings.append("mesh is not watertight after postprocess")
    report = {
        "status": "passed" if not errors else "failed",
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
        "watertight": watertight,
        "finite_vertices": bool(np.isfinite(vertices).all()),
        "uv_vertices": int(len(uv)) if uv is not None else 0,
        "texture_kind": getattr(mesh.visual, "kind", None),
        "texture_size": image_size,
        "bounds": bounds.tolist() if bounds.shape == (2, 3) else None,
        "errors": errors,
        "warnings": warnings,
    }
    if errors:
        raise ValueError("; ".join(errors))
    return report


def write_texture_manifest(mesh, output: Path, quality: QualitySettings) -> dict[str, Any]:
    """Extract the embedded base-color image for inspection and packaging."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    image = _texture_image(mesh)
    if image is None:
        raise ValueError("cannot write texture manifest without a base-color image")
    texture_path = output / "basecolor.png"
    image.save(texture_path)
    return {
        "status": "passed",
        "source": "sam3d_texture_baking",
        "path": texture_path.name,
        "size": list(image.size),
        "format": "PNG",
        "quality": quality.as_dict(),
    }
