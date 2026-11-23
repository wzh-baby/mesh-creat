"""Inference-time SAM3D fusion. No mesh deformation or silhouette loss.

This is an experimental frozen-model adapter, not a reproduction of Scene-SAM3D.
Reliability is view-level; latent sign agreement is NOT physical visibility.
The adapter shares shape but integrates camera-dependent pose states separately.
Only the Euler sampler is supported, so helper state integration is unambiguous.
"""

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FusionOptions:
    mode: str = "consensus"
    early_fraction: float = 0.6
    strength: float = 0.8

    def __post_init__(self):
        if self.mode not in {"single", "mean", "consensus"}:
            raise ValueError("Unknown fusion mode")
        if not 0 <= self.early_fraction <= 1 or not 0 <= self.strength <= 1:
            raise ValueError("Fusion fraction and strength must be in [0, 1]")


def fuse_velocities(values, weights, mode, strength):
    """Fuse homologous latent updates, with anchor fallback on a tied vote.

    A zero-weight observation contributes neither a vote nor an update. Vote
    magnitude is independent of velocity magnitude, so an outlier cannot win
    just by proposing a very large step. Conflicting hypotheses are suppressed,
    not interpreted as empty-space observations.
    """
    if len(values) != len(weights) or not values:
        raise ValueError("Expected one weight per velocity")
    if any(not math.isfinite(w) or w < 0 for w in weights) or weights[0] <= 0:
        raise ValueError("Weights must be finite, nonnegative; anchor must be positive")
    if any(v.shape != values[0].shape for v in values):
        raise ValueError("Velocity shapes differ")
    if mode not in {"single", "mean", "consensus"} or not 0 <= strength <= 1:
        raise ValueError("Invalid fusion mode or strength")
    if mode == "single" or strength == 0 or sum(weights[1:]) == 0:
        return values[0], {"conflict_fraction": 0.0, "relative_update": 0.0}
    stacked = torch.stack(values).float()
    w = torch.tensor(weights, device=stacked.device).reshape(
        (len(weights),) + (1,) * values[0].ndim
    )
    signs = stacked.sign()
    vote = (signs * w).sum(0).sign()
    vote = torch.where(vote == 0, signs[0], vote)
    agreement = signs == vote.unsqueeze(0)
    accepted = w * agreement if mode == "consensus" else w
    denom = accepted.sum(0)
    combined = (stacked * accepted).sum(0) / denom.clamp_min(1e-12)
    combined = torch.where(denom > 0, combined, stacked[0])
    result = stacked[0].lerp(combined, strength)
    stats = {
        "conflict_fraction": float(
            ((~agreement).float() * w).sum() / (w.sum() * values[0].numel())
        ),
        "relative_update": float(
            (result - stacked[0]).norm() / stacked[0].norm().clamp_min(1e-12)
        ),
    }
    return result.to(values[0].dtype), stats


class VelocityFusion:
    """Wrap one generator's CFG forward, retaining per-camera pose trajectories."""

    def __init__(self, forward, conditions, weights, options, steps, time_scale):
        self.forward = forward
        self.conditions = conditions
        self.weights = weights
        self.options = options
        self.limit = math.ceil(steps * options.early_fraction)
        self.time_scale = time_scale
        self.pose_states = None
        self.pose_velocities = None
        self.previous_time = None
        self.records = []

    def __call__(self, x, t, *args, **kwargs):
        anchor = self.forward(x, t, *args, **kwargs)
        step = len(self.records)
        now = float(t.reshape(-1)[0]) / self.time_scale
        active = (
            step < self.limit
            and self.options.mode != "single"
            and self.options.strength > 0
            and sum(self.weights[1:]) > 0
        )
        record = {"step": step, "time": now, "helper_fusion": active}
        if not active:
            self.records.append(record)
            return anchor
        is_dict = isinstance(x, dict)
        if is_dict:
            if "shape" not in x or "shape" not in anchor:
                raise ValueError("SAM3D shape latent missing")
            if self.pose_states is None:
                self.pose_states = [
                    {k: v.clone() for k, v in x.items() if k != "shape"}
                    for _ in self.conditions
                ]
            elif self.previous_time is not None:
                dt = now - self.previous_time
                for state, velocity in zip(self.pose_states, self.pose_velocities):
                    for k in state:
                        state[k] = state[k] + dt * velocity[k]
        predictions = [anchor["shape"] if is_dict else anchor]
        next_pose_velocities = []
        for i, (condition_args, condition_kwargs) in enumerate(self.conditions):
            if self.weights[i + 1] == 0:
                predictions.append(predictions[0])
                next_pose_velocities.append(
                    {k: torch.zeros_like(v) for k, v in self.pose_states[i].items()}
                    if is_dict
                    else {}
                )
                continue
            helper_x = {**self.pose_states[i], "shape": x["shape"]} if is_dict else x
            # d is a sampler input, not an image condition. Do not copy anchor
            # image/pointmap kwargs over the helper's independently encoded input.
            helper_kwargs = dict(condition_kwargs)
            if "d" in kwargs:
                helper_kwargs["d"] = kwargs["d"]
            result = self.forward(helper_x, t, *condition_args, **helper_kwargs)
            predictions.append(result["shape"] if is_dict else result)
            next_pose_velocities.append(
                {k: v for k, v in result.items() if k != "shape"} if is_dict else {}
            )
        self.pose_velocities = next_pose_velocities
        self.previous_time = now
        fused, stats = fuse_velocities(
            predictions, self.weights, self.options.mode, self.options.strength
        )
        record.update(stats)
        self.records.append(record)
        return {**anchor, "shape": fused} if is_dict else fused


@contextmanager
def generation_fusion(pipeline, helper_inputs, weights, options, trace, stages=("ss", "slat")):
    """Install per-stage hooks temporarily; restore even when inference fails."""
    if len(weights) != len(helper_inputs) + 1:
        raise ValueError("Input/weight count mismatch")
    if len(set(stages)) != len(stages) or set(stages) - {"ss", "slat"}:
        raise ValueError("Fusion stages must be unique members of ss, slat")
    originals = {}
    for stage, method_name in [
        ("ss", "sample_sparse_structure"),
        ("slat", "sample_slat"),
    ]:
        if stage not in stages:
            continue
        original = getattr(pipeline, method_name)
        originals[method_name] = (original, method_name in pipeline.__dict__)

        def wrapped(main_input, *args, _stage=stage, _original=original, **kwargs):
            generator = pipeline.models[f"{_stage}_generator"]
            if generator._solver_method != "euler":
                raise ValueError("Multi-view helper pose integration requires Euler")
            conditions = []
            dtype = pipeline.shape_model_dtype if _stage == "ss" else pipeline.dtype
            with torch.autocast("cuda", dtype=dtype):
                for helper in helper_inputs:
                    cargs, ckwargs = pipeline.get_condition_input(
                        pipeline.condition_embedders[f"{_stage}_condition_embedder"],
                        helper[_stage],
                        getattr(pipeline, f"{_stage}_condition_input_mapping"),
                    )
                    if _stage == "slat":
                        coords = args[0] if args else kwargs["coords"]
                        cargs = tuple(cargs) + (coords.cpu().numpy(),)
                    conditions.append((cargs, ckwargs))
            model = generator.reverse_fn
            previous = model.forward
            had_override = "forward" in model.__dict__
            steps = kwargs.get("inference_steps") or generator.inference_steps
            adapter = VelocityFusion(
                previous, conditions, weights, options, steps, generator.time_scale
            )
            model.forward = adapter
            try:
                return _original(main_input, *args, **kwargs)
            finally:
                trace[_stage] = adapter.records
                if had_override:
                    model.forward = previous
                else:
                    del model.forward

        setattr(pipeline, method_name, wrapped)
    try:
        yield
    finally:
        for name, (original, had_override) in originals.items():
            if had_override:
                setattr(pipeline, name, original)
            else:
                delattr(pipeline, name)
