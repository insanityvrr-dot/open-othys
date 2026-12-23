"""Low-rank adapters. Parameter names and shapes match mlx-lm's LoRALinear,
so adapters trained here can be exported and loaded by mlx-lm."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field

try:                                  # LoRAConfig is shared with the PyTorch backend
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_unflatten
    _Module = nn.Module
except ImportError:                   # pragma: no cover - PyTorch-only installs
    mx = nn = tree_unflatten = None
    _Module = object


@dataclass
class LoRAConfig:
    rank: int = 8
    scale: float = 20.0
    targets: list = field(default_factory=list)   # module paths inside a block; [] = stage defaults
    num_layers: int = -1                           # adapt only the last N blocks (-1 = all)
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def linear_dims(linear) -> tuple[int, int]:
    out_dims, in_dims = linear.weight.shape
    if nn is not None and isinstance(linear, nn.QuantizedLinear):
        in_dims = in_dims * 32 // linear.bits
    return in_dims, out_dims


class LoRALinear(_Module):
    def __init__(self, linear: nn.Module, rank: int = 8, scale: float = 20.0):
        super().__init__()
        in_dims, out_dims = linear_dims(linear)
        self.linear = linear
        self.scale = scale
        self.lora_a = mx.zeros((in_dims, rank))
        self.lora_b = mx.zeros((rank, out_dims))

    def __call__(self, x):
        y = self.linear(x)
        z = (x @ self.lora_a.astype(x.dtype)) @ self.lora_b.astype(x.dtype)
        return y + (self.scale * z).astype(y.dtype)


def wrap_lora(module, paths, rank: int, scale: float, optional: bool = False) -> dict:
    """Replace the linears at ``paths`` with LoRA-wrapped versions. With
    ``optional``, paths this block does not have are skipped (blocks of one model
    can differ, e.g. Gemma 4's global layers have no ``v_proj``).

    Returns ``{path: (in_dims, out_dims)}`` for the paths that were wrapped.
    """
    named = dict(module.named_modules())
    dims = {}
    new = []
    for p in paths:
        if p not in named:
            if optional:
                continue
            raise KeyError(f"LoRA target '{p}' not found in block")
        lin = named[p]
        dims[p] = linear_dims(lin)
        new.append((p, LoRALinear(lin, rank, scale)))
    module.update_modules(tree_unflatten(new))
    return dims


def init_adapter(in_dims: int, out_dims: int, rank: int, key) -> tuple:
    s = 1 / math.sqrt(in_dims)
    a = mx.random.uniform(low=-s, high=s, shape=(in_dims, rank), key=key)
    b = mx.zeros((rank, out_dims))
    return a, b
