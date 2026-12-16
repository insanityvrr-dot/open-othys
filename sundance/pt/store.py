"""The shard store for PyTorch: same files, same transactions, safetensors via torch."""

from __future__ import annotations

from pathlib import Path

from ..store import BlockCache, ShardStore  # noqa: F401


class TorchShardStore(ShardStore):
    """Shards are read into CPU memory; the trainer moves what it needs to the GPU."""

    def _load_file(self, path: Path, lazy: bool) -> dict:
        from safetensors.torch import load_file
        return load_file(str(path), device="cpu")

    def _save_file(self, path: Path, flat: dict) -> None:
        from safetensors.torch import save_file
        save_file({k: v.detach().to("cpu").contiguous() for k, v in flat.items()}, str(path))

    def writer(self, name, layout):          # the MLX streaming writer is not used here
        raise NotImplementedError("the PyTorch backend writes whole shards")
