"""SAM3D model loading and filesystem helpers."""

import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = (
    ROOT
    / "checkpoints/modelscope-cache/models/facebook--sam-3d-objects/snapshots/master/checkpoints"
)


def mesh_library_environment(env):
    """Include the bundled OpenGL runtime when launching a mesh worker."""
    runtime = Path(env.get("SAM3D_RUNTIME", ROOT / "checkpoints/sam3d-runtime"))
    library = str(runtime / "render-gl/lib")
    paths = env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
    if Path(library).is_dir() and library not in paths:
        return {**env, "LD_LIBRARY_PATH": os.pathsep.join([p for p in paths if p] + [library])}
    return env


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve(base, value):
    path = Path(value)
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def load_pipeline(weights, *, external_depth=False):
    os.environ.setdefault("LIDRA_SKIP_INIT", "1")
    os.environ.setdefault("ATTN_BACKEND", "sdpa")
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
    # Keep the bundled MoGe implementation ahead of optional site packages so the
    # point-map pipeline is self-contained.
    for dependency_root in (ROOT / "third_party", ROOT / "third_party/sam-3d-objects"):
        if dependency_root.exists():
            sys.path.insert(0, str(dependency_root))
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    original = torch.hub.load
    dino = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"

    def local_hub(repo_or_dir, model, *args, **kwargs):
        if repo_or_dir == "facebookresearch/dinov2" and (dino / "hubconf.py").exists():
            repo_or_dir, kwargs["source"] = str(dino), "local"
            # SAM3D loads the condition encoder tensors strictly from its own
            # checkpoint; avoid an unnecessary external DINO weight download.
            if model == "dinov2_vitl14_reg":
                kwargs["pretrained"] = False
        return original(repo_or_dir, model, *args, **kwargs)

    cfg = OmegaConf.load(weights / "pipeline.yaml")
    cfg.workspace_dir = str(weights.resolve())
    cfg.compile_model = False
    cfg.rendering_engine = "pytorch3d"
    if external_depth:
        cfg.depth_model = None
    else:
        cfg.depth_model.model.pretrained_model_name_or_path = str(ROOT / "checkpoints/moge-vitl/model.pt")
    torch.hub.load = local_hub
    try:
        pipeline = instantiate(cfg)
    finally:
        torch.hub.load = original
    return pipeline, cfg
