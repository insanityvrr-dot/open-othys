"""Optimizers that operate on one shard at a time.

State (Adam moments) is passed in and returned as flat dicts so it can live on
disk next to the weights it belongs to. The AdamW rule matches
``mlx.optimizers.AdamW(bias_correction=True)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict


@dataclass
class OptConfig:
    kind: str = "adamw"            # "adamw" or "sgd"
    lr: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.01
    decay_min_ndim: int = 2        # decay only tensors with at least this many dims (0 = all)
    warmup_steps: int = 0
    total_steps: int = 0           # > 0 enables cosine decay to lr * min_lr_ratio
    min_lr_ratio: float = 0.1
    clip: float = 0.0              # gradient-norm clip (0 = off)
    clip_mode: str = "shard"       # "shard": clip each shard on its own; "global": exact
                                   # whole-model clip, at the cost of a second backward pass

    def to_dict(self) -> dict:
        return asdict(self)


def suggested_lr(d_model: int) -> float:
    """A conservative learning rate for training from scratch at tiny batch sizes.

    Adam's early steps move every weight by about the learning rate, so the
    change in a layer's output grows with its width. 3e-4 is fine for narrow
    models; wide models need proportionally less or the loss spikes."""
    return min(3e-4, 0.1 / d_model)


def lr_at(cfg: OptConfig, step: int) -> float:
    """Learning rate for the 1-based update number ``step``."""
    if cfg.warmup_steps and step <= cfg.warmup_steps:
        return cfg.lr * step / cfg.warmup_steps
    if cfg.total_steps and cfg.total_steps > cfg.warmup_steps:
        p = min(1.0, (step - cfg.warmup_steps) / (cfg.total_steps - cfg.warmup_steps))
        floor = cfg.lr * cfg.min_lr_ratio
        return floor + 0.5 * (cfg.lr - floor) * (1 + math.cos(math.pi * p))
    return cfg.lr


def clip_scale(cfg: OptConfig, grads: dict):
    import mlx.core as mx
    """Scale factor for per-shard gradient-norm clipping (None when off)."""
    if not cfg.clip or not grads:
        return None
    total = mx.sqrt(sum(mx.sum(mx.square(g.astype(mx.float32))) for g in grads.values()))
    scale = mx.minimum(1.0, cfg.clip / (total + 1e-12))
    mx.eval(scale)
    return scale


def update_one(cfg: OptConfig, lr: float, t: int, p, g, m=None, v=None):
    """MLX: update a single tensor. Returns ``(new_p, new_m, new_v)``; the moments are
    ``None`` for SGD. ``t`` is the 1-based number of updates this tensor has seen."""
    import mlx.core as mx
    decay = cfg.weight_decay if (cfg.weight_decay and p.ndim >= cfg.decay_min_ndim) else 0.0
    dt = p.dtype
    if cfg.kind == "sgd":
        if decay:
            p = p * (1 - lr * decay)
        return (p - lr * g).astype(dt), None, None
    if cfg.kind != "adamw":
        raise ValueError(f"Unknown optimizer {cfg.kind}")
    if g.dtype != mx.float32:
        g = g.astype(mx.float32)
    m = (1 - cfg.beta1) * g if m is None else cfg.beta1 * m + (1 - cfg.beta1) * g
    v = (1 - cfg.beta2) * mx.square(g) if v is None else cfg.beta2 * v + (1 - cfg.beta2) * mx.square(g)
    c1 = lr / (1 - cfg.beta1 ** t)
    c2 = 1.0 / math.sqrt(1 - cfg.beta2 ** t)
    if decay:
        p = p * (1 - lr * decay)
    return (p - (c1 * m) / (mx.sqrt(v) * c2 + cfg.eps)).astype(dt), m, v


def apply_update(cfg: OptConfig, lr: float, t: int, params: dict, grads: dict, state: dict,
                 clip: bool = True):
    """Update ``params`` in place for the keys in ``grads``; returns ``(params, new_state)``.

    ``grads`` and ``state`` are consumed (entries are popped) so memory for old
    tensors is released tensor by tensor. ``state`` holds ``m:<key>`` / ``v:<key>``.
    """
    import mlx.core as mx
    scale = clip_scale(cfg, grads) if clip else None
    new_s = {}
    for k in list(grads.keys()):
        g = grads.pop(k)
        if scale is not None:
            g = g * scale.astype(g.dtype)
        new_p, m, v = update_one(cfg, lr, t, params[k], g, state.pop("m:" + k, None), state.pop("v:" + k, None))
        params[k] = new_p
        if m is not None:
            new_s["m:" + k], new_s["v:" + k] = m, v
            mx.eval(new_p, m, v)
        else:
            mx.eval(new_p)
        del g, new_p, m, v
    return params, new_s
