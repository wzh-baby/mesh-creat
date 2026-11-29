#!/usr/bin/env python3
"""Generate SAM3D assets with early, conflict-aware multi-view conditioning.

Run through pipeline.py reconstruct CONFIG [--mode all]. Config paths are relative
to the JSON file. Outputs are new directories; existing results are never replaced.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from multiview_inputs import load_views
from PIL import Image
from sam3d_common import DEFAULT_WEIGHTS, digest, load_pipeline, resolve
from sam3d_quality import QualitySettings, validate_textured_mesh, write_texture_manifest


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("config", type=Path)
    p.add_argument(
        "--mode", choices=["single", "mean", "consensus", "all"], default="consensus"
    )
    p.add_argument("--plan", action="store_true")
    p.add_argument(
        "--output", type=Path, help="Override the output directory (relative to cwd)"
    )
    p.add_argument(
        "--fusion-stages",
        nargs="+",
        choices=["ss", "slat"],
        help="Override fused stages; default is both, as in existing runs",
    )
    a = p.parse_args()
    config_path = a.config.resolve()
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    configured_output = (
        a.output.resolve()
        if a.output
        else resolve(config_path.parent, raw_config["output"])
    )
    # Production recipes can request a vision-agent mask audit. Plan mode is
    # intentionally side-effect free; actual runs audit and correct masks before
    # load_views computes crops, quality, and fusion weights.
    if not a.plan and raw_config.get("mask_agent", {}).get("enabled", False):
        from mask_agent import audit_and_correct
        agent_workspace = configured_output.parent / f".{configured_output.name}.mask_agent"
        corrected_config = audit_and_correct(config_path, agent_workspace)
        config, views = load_views(corrected_config)
        config_path = corrected_config
    else:
        config, views = load_views(config_path)
    meters_per_unit = config.get("meters_per_unit")
    if meters_per_unit is not None and (
        type(meters_per_unit) not in (int, float)
        or not math.isfinite(meters_per_unit)
        or meters_per_unit <= 0
    ):
        raise ValueError("meters_per_unit must be positive and finite")
    output = configured_output
    stages = a.fusion_stages or config.get("fusion_stages", ["ss", "slat"])
    if not stages or len(set(stages)) != len(stages) or set(stages) - {"ss", "slat"}:
        raise ValueError("fusion_stages must contain unique ss/slat entries")
    from multiview_fusion import FusionOptions, generation_fusion

    options = config.get("fusion", {})
    FusionOptions(**options)
    modes = ["single", "mean", "consensus"] if a.mode == "all" else [a.mode]
    seeds = config.get("seeds", [42])
    if (
        not seeds
        or any(type(seed) is not int for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("seeds must be a nonempty list of unique integers")
    for name in ["stage1_steps", "stage2_steps"]:
        if type(config.get(name, 25)) is not int or config.get(name, 25) <= 0:
            raise ValueError(f"{name} must be a positive integer")
    trial_count = int(config.get("anchor_trials", 1))
    if trial_count < 1 or trial_count > len(views):
        raise ValueError("anchor_trials must be between 1 and the number of views")
    anchor_weight = float(config.get("anchor_weight", 1.0))
    if not math.isfinite(anchor_weight) or anchor_weight <= 0:
        raise ValueError("anchor_weight must be positive and finite")
    quality = QualitySettings.from_config(config)
    anchors = [views[0]] + sorted(views[1:], key=lambda v: -v["quality"])[
        : trial_count - 1
    ]
    trials = []
    for anchor in anchors:
        ordered = [dict(anchor)] + [dict(v) for v in views if v["id"] != anchor["id"]]
        for v in ordered:
            v["weight"] = min(1.0, v["quality"] / anchor["quality"])
        ordered[0]["weight"] = anchor_weight
        trials.append(ordered)
    runs = [
        (
            ordered,
            mode,
            int(seed),
            (output / f"anchor-{ordered[0]['id']}" if trial_count > 1 else output)
            / f"{mode}-seed{seed}",
        )
        for ordered in trials
        for mode in modes
        for seed in seeds
    ]
    if not a.plan and output.exists():
        raise FileExistsError(
            "Output directory already exists; choose a new output directory"
        )
    plan = {
        "object": config["object"],
        "anchor": views[0]["id"],
        "workflow": "multiview",
        "reconstruction_input_policy": config.get(
            "reconstruction_frame_policy", "explicit_views"
        ),
        "frame_decisions": config.get("frame_decisions", {}),
        "views": [{k: v for k, v in row.items() if k != "rgba"} for row in trials[0]],
        "structure_views": config.get("structure_views", []),
        "fusion": options,
        "fusion_stages": stages,
        "modes": modes,
        "seeds": seeds,
        "output": str(output),
        "anchor_trials": [v["id"] for v in anchors],
        "anchor_weight": anchor_weight,
        "geometry_post_optimization": False,
        "quality": quality.as_dict(),
        "mask_agent": config.get("mask_agent", {"enabled": False}),
        "detail_geometry": config.get("detail_geometry", {"enabled": False}),
        "meters_per_unit": meters_per_unit,
        "visibility_model": "view reliability; no per-part 3D visibility or amodal completion",
    }
    plan["implementation_sha256"] = {
        name: digest(Path(__file__).parent / name)
        for name in [
            "run_sam3d_multiview.py",
            "multiview_fusion.py",
            "multiview_inputs.py",
            "sam3d_common.py",
        ]
    }
    plan["config_sha256"] = digest(a.config)
    if a.plan:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    import torch
    from omegaconf import OmegaConf

    output.mkdir(parents=True, exist_ok=False)
    (output / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for view in views:
        Image.fromarray(view["rgba"]).save(output / f"input-{view['id']}.png")
    weights = resolve(
        a.config.resolve().parent,
        config.get(
            "weights",
            str(DEFAULT_WEIGHTS),
        ),
    )
    if config.get("depth_source"):
        from projected_pointmaps import load_external_pipeline
        pipeline, resolved_config = load_external_pipeline(weights, config_path, config, views)
    else:
        pipeline, resolved_config = load_pipeline(weights)
    prepared = {}
    with torch.inference_mode():
        for view in views:
            rgba = view["rgba"]
            pointmap = pipeline.compute_pointmap(rgba)["pointmap"]
            prepared[view["id"]] = {
                "ss": pipeline.preprocess_image(
                    rgba, pipeline.ss_preprocessor, pointmap=pointmap
                ),
                "slat": pipeline.preprocess_image(rgba, pipeline.slat_preprocessor),
            }
    manifest = {**plan, "runs": []}
    for ordered, mode, seed, dest in runs:
        dest.mkdir(parents=True)
        OmegaConf.save(resolved_config, dest / "pipeline_resolved.yaml")
        trace = {}
        settings = FusionOptions(**{**options, "mode": mode})
        metadata = {
            "status": "running",
            "mode": mode,
            "seed": seed,
            "anchor": ordered[0]["id"],
            "reconstruction_input_policy": config.get(
                "reconstruction_frame_policy", "explicit_views"
            ),
            "structure_views": config.get("structure_views", []),
            "fusion": settings.__dict__,
            "fusion_stages": stages,
            "views": [{k: v for k, v in row.items() if k != "rgba"} for row in ordered],
            "geometry_post_optimization": False,
            "quality": quality.as_dict(),
            "model": "SAM3D Objects frozen weights",
            "visibility_model": plan["visibility_model"],
        }
        report = dest / "run.json"
        report.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        start = time.time()
        torch.cuda.reset_peak_memory_stats()
        print(f"START {mode} seed={seed} anchor={ordered[0]['id']}", flush=True)
        try:
            with (
                torch.inference_mode(),
                generation_fusion(
                    pipeline,
                    [prepared[v["id"]] for v in ordered[1:]],
                    [v["weight"] for v in ordered],
                    settings,
                    trace,
                    stages=tuple(stages),
                ),
            ):
                result = pipeline.run(
                    ordered[0]["rgba"],
                    None,
                    seed,
                    with_mesh_postprocess=quality.mesh_postprocess,
                    with_texture_baking=quality.texture_baking,
                    with_layout_postprocess=quality.layout_postprocess,
                    use_vertex_color=quality.vertex_color,
                    simplify=quality.simplify,
                    fill_holes=quality.fill_holes,
                    fill_holes_max_size=quality.fill_holes_max_size,
                    texture_size=quality.texture_size,
                    stage1_inference_steps=config.get("stage1_steps", 25),
                    stage2_inference_steps=config.get("stage2_steps", 25),
                )
            mesh = result["glb"]
            if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
                raise ValueError("Generated geometry is empty or nonfinite")
            # Explicit production recipes opt into the strict high-quality
            # artifacts. Legacy/minimal recipes keep their historical output
            # contract so lightweight entry-point tests and callers remain
            # compatible.
            strict_quality = "quality" in config
            mesh.export(dest / "mesh.glb")
            if strict_quality:
                quality_report = validate_textured_mesh(mesh, texture_size=quality.texture_size)
                texture_manifest = write_texture_manifest(mesh, dest / "textures", quality)
                (dest / "quality_gate.json").write_text(
                    json.dumps(quality_report, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                (dest / "texture_manifest.json").write_text(
                    json.dumps(texture_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            np.savez_compressed(
                dest / "prediction_arrays.npz",
                **{k: v.cpu().numpy() for k, v in result.items() if torch.is_tensor(v)},
            )
            metadata.update(
                status="generated_not_structure_verified",
                seconds=time.time() - start,
                vertices=len(mesh.vertices),
                faces=len(mesh.faces),
                watertight=bool(mesh.is_watertight),
                bounds=mesh.bounds.tolist(),
                mesh_sha256=digest(dest / "mesh.glb"),
                peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30,
                quality_gate="passed" if strict_quality else "not_requested",
                texture_manifest="texture_manifest.json" if strict_quality else None,
            )
        except Exception as exc:
            metadata.update(status="failed", error=str(exc))
            raise
        finally:
            (dest / "fusion_trace.json").write_text(
                json.dumps(trace, indent=2), encoding="utf-8"
            )
            report.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        manifest["runs"].append(
            {"mode": mode, "seed": seed, "directory": str(dest), **metadata}
        )
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"DONE {mode} {metadata['seconds']:.1f}s watertight={metadata['watertight']}",
            flush=True,
        )
        del result
        torch.cuda.empty_cache()

    # Detail compilation is deliberately a post-SAM3D stage.  It observes
    # enclosed negative spaces (handles, slots, cavities) in the source views,
    # emits registered local candidates, and can fail closed before any
    # structural/physics export.  The default remains disabled for legacy
    # recipes; production articulated recipes enable it explicitly.
    detail_cfg = config.get("detail_geometry", {})
    if detail_cfg.get("enabled", False):
        from detail_geometry_compiler import audit_generation

        detail_root = output / detail_cfg.get("output_dir", "detail_validation")
        detail_report = audit_generation(
            output,
            detail_root,
            strict=bool(detail_cfg.get("strict", True)),
            min_area=int(detail_cfg.get("min_hole_area", 64)),
        )
        plan["detail_geometry"] = {
            "enabled": True,
            "strict": bool(detail_cfg.get("strict", True)),
            "report": str(detail_root / "detail_report.json"),
            "status": detail_report["status"],
            "assembled_assets": [
                r["assembly"]["path"]
                for r in detail_report.get("runs", [])
                if isinstance(r.get("assembly"), dict) and r["assembly"].get("status") == "assembled"
            ],
        }
        (output / "plan.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
