#!/usr/bin/env python3
"""Run the official SAM 3D Objects pipeline on a packaged RGB/mask pair."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("LIDRA_SKIP_INIT", "1")
os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
sys.path.insert(0, str(ROOT / "third_party/sam-3d-objects"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--weights",
        type=Path,
        default=ROOT
        / "checkpoints/modelscope-cache/models/facebook--sam-3d-objects/snapshots/master/checkpoints",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    import numpy as np
    from PIL import Image
    import torch
    from omegaconf import OmegaConf
    from hydra.utils import instantiate

    # Reuse the official DINO source already downloaded for this pipeline.
    # torch.hub's GitHub ref discovery can fail despite a complete local cache.
    dino_cache = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    original_hub_load = torch.hub.load

    def cached_hub_load(repo_or_dir, model, *model_args, **kwargs):
        if (
            repo_or_dir == "facebookresearch/dinov2"
            and (dino_cache / "hubconf.py").is_file()
        ):
            repo_or_dir = str(dino_cache)
            kwargs["source"] = "local"
        return original_hub_load(repo_or_dir, model, *model_args, **kwargs)

    torch.hub.load = cached_hub_load

    rgb = np.asarray(Image.open(args.input / "rgb.png").convert("RGB"))
    mask = np.asarray(Image.open(args.input / "mask.png").convert("L")) > 127
    if rgb.shape[:2] != mask.shape or not mask.any():
        raise ValueError("RGB/mask size mismatch or empty mask")
    rgba = np.concatenate([rgb, (mask.astype(np.uint8) * 255)[..., None]], axis=-1)
    Image.fromarray(rgba).save(args.output / "input_rgba.png")
    cfg = OmegaConf.load(args.weights / "pipeline.yaml")
    cfg.workspace_dir = str(args.weights.resolve())
    cfg.compile_model = False
    cfg.rendering_engine = "pytorch3d"
    cfg.depth_model.model.pretrained_model_name_or_path = str(
        ROOT / "checkpoints/moge-vitl/model.pt"
    )
    OmegaConf.save(cfg, args.output / "pipeline_resolved.yaml")
    metadata = {
        "status": "loading",
        "model": "SAM 3D Objects",
        "seed": args.seed,
        "weight_source": "https://www.modelscope.cn/models/facebook/sam-3d-objects",
        "input": str(args.input.resolve()),
        "input_sha256": {n: sha256(args.input / n) for n in ("rgb.png", "mask.png")},
        "external_stereo_depth_used": False,
        "pointmap_source": "SAM 3D built-in MoGe; predicted, not measured metric depth",
        "metric_scale_validated": False,
        "multi_view_refined": False,
        "coordinates": "mesh.glb is official y-up canonical export; pose tensors use original SAM3D conventions",
    }

    def save_status():
        (args.output / "run.json").write_text(json.dumps(metadata, indent=2))

    save_status()
    t = time.time()
    pipeline = instantiate(cfg)
    metadata.update(status="inference", load_seconds=time.time() - t)
    save_status()
    with torch.inference_mode():
        out = pipeline.run(
            rgba,
            None,
            args.seed,
            stage1_only=False,
            with_mesh_postprocess=False,
            with_texture_baking=False,
            with_layout_postprocess=False,
            use_vertex_color=True,
            pointmap=None,
        )
    mesh = out["glb"]
    mesh.export(args.output / "mesh.glb")
    mesh.export(args.output / "mesh.ply")
    if out.get("gs") is not None:
        out["gs"].save_ply(str(args.output / "gaussians.ply"))
    tensors = {
        k: v.detach().cpu().numpy() for k, v in out.items() if torch.is_tensor(v)
    }
    np.savez_compressed(args.output / "prediction_arrays.npz", **tensors)
    # Preserve raw canonical mesh for later baking without running diffusion again.
    raw = out["mesh"][0]
    np.savez_compressed(
        args.output / "raw_mesh.npz",
        vertices=raw.vertices.detach().cpu().numpy(),
        faces=raw.faces.detach().cpu().numpy(),
        vertex_attrs=raw.vertex_attrs.detach().cpu().numpy(),
    )
    metadata.update(
        status="candidate_generated",
        total_seconds=time.time() - t,
        vertices=len(mesh.vertices),
        faces=len(mesh.faces),
        watertight=bool(mesh.is_watertight),
        bounds=mesh.bounds.tolist(),
        output_keys=list(out),
        peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30,
    )
    save_status()
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
