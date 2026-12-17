"""The shard store for PyTorch: same files and transactions, read and written by
the Rust core (no safetensors package needed)."""

from __future__ import annotations

from pathlib import Path

from ..store import BlockCache, ShardStore, _core  # noqa: F401


def _dtypes() -> dict:
    import torch
    table = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16", torch.float64: "F64",
             torch.int64: "I64", torch.int32: "I32", torch.int16: "I16", torch.int8: "I8",
             torch.uint8: "U8", torch.bool: "BOOL"}
    for name, code in (("uint16", "U16"), ("uint32", "U32"), ("uint64", "U64")):
        if hasattr(torch, name):
            table[getattr(torch, name)] = code
    return table


def to_torch(dtype: str, shape, buf):
    import torch
    dt = {v: k for k, v in _dtypes().items()}[dtype]
    if len(buf) == 0:
        return torch.empty(tuple(shape), dtype=dt)
    return torch.frombuffer(buf, dtype=dt).reshape(tuple(shape))


def to_bytes(t):
    """(dtype code, shape, byte buffer) for a tensor, copied to the CPU."""
    import torch
    t = t.detach().to("cpu").contiguous()
    code = _dtypes()[t.dtype]
    flat = t.reshape(-1)
    if flat.dtype != torch.uint8:
        flat = flat.view(torch.uint8)
    return code, list(t.shape), flat.numpy()


class TorchShardStore(ShardStore):
    """Shards are read into CPU memory; the trainer moves what it needs to the GPU."""

    def _load_file(self, path: Path, lazy: bool) -> dict:
        _, items = _core.load(str(path))
        return {name: to_torch(dt, shape, buf) for name, dt, shape, buf in items}

    def _save_file(self, path: Path, flat: dict) -> None:
        _core.save(str(path), [(k, *to_bytes(v)) for k, v in flat.items()])

    def writer(self, name, layout):          # the MLX streaming writer is not used here
        raise NotImplementedError("the PyTorch backend writes whole shards")
