"""On-disk shard store with transactional commits, plus a memory-budgeted cache.

A model is a directory of safetensors "shards" (one per block, expert, or
optimizer-state group). Training never needs the whole model in memory: shards
are loaded one at a time, updated, and written back.

Crash safety: updated shards are written as ``<name>.next.safetensors`` and only
become live when ``commit()`` runs. ``commit()`` writes a journal first, so a
crash at any point either rolls the whole transaction forward or discards it.

Everything that touches the disk (the file format, commits, recovery,
read-ahead and integrity checks) lives in the Rust core, ``othys._core``.
Python keeps the tensors and the maths.
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from pathlib import Path

try:
    from . import _core
except ImportError as e:  # pragma: no cover - only on a broken install
    raise ImportError(
        "Othys's Rust core (othys._core) is not installed. Install a release wheel "
        "(see the README), or install Rust from https://rustup.rs and reinstall from source."
    ) from e

FORMAT_VERSION = 1
MANIFEST = "othys.json"
LEGACY_MANIFEST = "sundance.json"   # models made before the rename to Othys


def migrate_legacy(root) -> None:
    """Rename a pre-Othys manifest in place (atomic), so old model folders keep working."""
    root = Path(root)
    old, new = root / LEGACY_MANIFEST, root / MANIFEST
    if old.exists() and not new.exists():
        os.replace(old, new)

JOURNAL = "COMMIT.json"


def nbytes(flat: dict) -> int:
    return sum(v.nbytes for v in flat.values())


def _atomic_json(path: Path, obj, durable: bool = False) -> None:
    _core.atomic_write(str(path), json.dumps(obj, indent=1).encode(), durable)


def _st_dtypes() -> dict:
    import mlx.core as mx
    return {mx.float32: "F32", mx.float16: "F16", mx.float64: "F64",
            mx.int8: "I8", mx.int16: "I16", mx.int32: "I32", mx.int64: "I64",
            mx.uint8: "U8", mx.uint16: "U16", mx.uint32: "U32", mx.uint64: "U64", mx.bool_: "BOOL"}


def streamable(flat: dict) -> bool:
    """True if every tensor has a dtype the (MLX) streaming writer can emit."""
    table = _st_dtypes()
    return all(v.dtype in table for v in flat.values())


class ShardWriter:
    """Writes a safetensors shard one tensor at a time.

    The header is written first from a declared layout, then each tensor's bytes
    are appended as soon as it is computed, so a shard far larger than free
    memory can be produced without ever holding it whole."""

    def __init__(self, store: "ShardStore", name: str, layout: list):
        self.store, self.name = store, name
        self.final = store._final(name) if store.inplace else store._next(name)
        self.tmp = self.final.with_name(self.final.name[: -len(".safetensors")] + ".tmp.safetensors")
        table = _st_dtypes()
        self.t0 = time.perf_counter()
        self._w = _core.StreamWriter(str(self.tmp), [(k, table[d], [int(x) for x in shape]) for k, d, shape in layout])

    def write(self, key: str, arr) -> None:
        import mlx.core as mx
        mx.eval(arr)
        view = memoryview(arr).cast("B") if arr.ndim else memoryview(bytes(memoryview(arr)))
        self._w.write(key, view)          # the core checks order and size

    def close(self) -> None:
        self._w.close(self.store.durable)
        os.replace(self.tmp, self.final)
        if not self.store.inplace:
            self.store.pending.add(self.name)
        st = self.store.stats
        st.write_s += time.perf_counter() - self.t0
        st.bytes_written += self.final.stat().st_size
        st.writes += 1


class IOStats:
    def __init__(self):
        self.bytes_read = 0
        self.bytes_written = 0
        self.read_s = 0.0
        self.write_s = 0.0
        self.reads = 0
        self.writes = 0

    def snapshot(self) -> dict:
        return dict(self.__dict__)


class ShardStore:
    def __init__(self, root, create: bool = False, inplace: bool = False, durable: bool = False):
        self.root = Path(root)
        self.dir = self.root / "shards"
        self.inplace = inplace
        self.durable = durable
        self.stats = IOStats()
        self.pending: set[str] = set()
        self._prefetcher = None
        if create:
            if (self.root / MANIFEST).exists():
                raise FileExistsError(f"{self.root} already holds an Othys model")
            self.dir.mkdir(parents=True, exist_ok=True)
            self.manifest = {"format": FORMAT_VERSION, "step": 0}
        else:
            migrate_legacy(self.root)
            if not (self.root / MANIFEST).exists():
                raise FileNotFoundError(f"No Othys model at {self.root}")
            self.recovered = self.recover()
            with open(self.root / MANIFEST) as f:
                self.manifest = json.load(f)
            if self.manifest.get("format") != FORMAT_VERSION:
                raise ValueError("Unsupported Othys store format")

    # ---- paths -----------------------------------------------------------
    def _final(self, name: str) -> Path:
        return self.dir / f"{name}.safetensors"

    def _next(self, name: str) -> Path:
        return self.dir / f"{name}.next.safetensors"

    def _live(self, name: str) -> Path:
        nxt = self._next(name)
        return nxt if (name in self.pending and nxt.exists()) else self._final(name)

    def exists(self, name: str) -> bool:
        return self._live(name).exists()

    def size(self, name: str) -> int:
        return self._live(name).stat().st_size

    def names(self) -> list[str]:
        out = set()
        for p in self.dir.glob("*.safetensors"):
            n = p.name[: -len(".safetensors")]
            if n.endswith(".next") or n.endswith(".tmp"):
                continue
            out.add(n)
        return sorted(out | self.pending)

    def total_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.dir.glob("*.safetensors"))

    # ---- read / write ----------------------------------------------------
    def load(self, name: str, lazy: bool = False) -> dict:
        """Read a shard. With ``lazy`` the tensors are only read from disk when
        first evaluated, so a caller can pull them through one at a time."""
        path = self._live(name)
        t0 = time.perf_counter()
        flat = self._load_file(path, lazy)
        self.stats.read_s += time.perf_counter() - t0
        self.stats.bytes_read += path.stat().st_size
        self.stats.reads += 1
        return flat

    # ---- file format hooks (MLX here; the PyTorch backend overrides them) ----
    def _load_file(self, path: Path, lazy: bool) -> dict:
        import mlx.core as mx
        flat = mx.load(str(path))
        if not lazy:
            mx.eval(list(flat.values()))
        return flat

    def _save_file(self, path: Path, flat: dict) -> None:
        import mlx.core as mx
        mx.save_safetensors(str(path), flat)

    def _write(self, path: Path, flat: dict) -> None:
        tmp = path.with_name(path.name[: -len(".safetensors")] + ".tmp.safetensors")
        t0 = time.perf_counter()
        self._save_file(tmp, flat)
        if self.durable:
            fd = os.open(tmp, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        os.replace(tmp, path)
        self.stats.write_s += time.perf_counter() - t0
        self.stats.bytes_written += path.stat().st_size
        self.stats.writes += 1

    def save(self, name: str, flat: dict) -> None:
        """Stage a new version of a shard inside the current transaction."""
        if self.inplace:
            self._write(self._final(name), flat)
        else:
            self._write(self._next(name), flat)
            self.pending.add(name)

    def writer(self, name: str, layout: list) -> ShardWriter:
        """Stage a new version of a shard, streamed tensor by tensor.
        ``layout`` is a list of ``(key, dtype, shape)`` in write order."""
        return ShardWriter(self, name, layout)

    def save_direct(self, name: str, flat: dict) -> None:
        """Write a shard outside any transaction (model creation / import)."""
        self._write(self._final(name), flat)

    # ---- transactions ----------------------------------------------------
    def write_manifest(self) -> None:
        _atomic_json(self.root / MANIFEST, self.manifest, self.durable)

    def commit(self, updates: dict | None = None) -> None:
        """Make every staged shard live together with the new manifest. Runs
        in the Rust core: journal, renames, manifest, then the journal is
        removed, so a crash anywhere is repaired by ``recover``."""
        new_manifest = {**self.manifest, **(updates or {})}
        _core.commit(str(self.root), str(self.dir), sorted(self.pending),
                     json.dumps(new_manifest, indent=1), self.durable)
        self.manifest = new_manifest
        self.pending.clear()

    def rollback(self) -> None:
        _core.rollback(str(self.dir), sorted(self.pending))
        self.pending.clear()

    def recover(self) -> str:
        """Bring the directory to a consistent state after a crash. Returns
        "clean", "rolled_forward" or "rolled_back"."""
        return _core.recover(str(self.root), str(self.dir))

    # ---- read-ahead and integrity ---------------------------------------
    def prefetch(self, name: str) -> None:
        """Warm the OS page cache for a shard on a background thread."""
        if self._prefetcher is None:
            self._prefetcher = _core.Prefetcher(4)
        self._prefetcher.submit(str(self._live(name)))

    def scan(self) -> dict:
        """Re-read every shard from disk and count NaN/Inf values, without
        loading anything into MLX or PyTorch."""
        bad, n, total = [], 0, 0
        for name in self.names():
            path = self._live(name)
            _, found = _core.nonfinite(str(path))
            bad += [f"{name}:{k}" for k, _ in found]
            n += 1
            total += path.stat().st_size
        return {"shards": n, "bytes": total, "non_finite": bad}


class BlockCache:
    """Keeps recently used shards in memory up to a byte budget.

    Budget 0 means pure streaming: a shard lives in memory only while in use.
    Dirty shards are written to the store when evicted or on ``flush()``.
    """

    def __init__(self, store: ShardStore, budget_bytes: int = 0):
        self.store = store
        self.budget = int(budget_bytes)
        self.entries: OrderedDict[str, list] = OrderedDict()  # name -> [flat, bytes, dirty]
        self.total = 0
        self.hits = 0
        self.misses = 0

    def exists(self, name: str) -> bool:
        return name in self.entries or self.store.exists(name)

    def cached(self, name: str) -> bool:
        return name in self.entries

    def get(self, name: str) -> dict:
        e = self.entries.get(name)
        if e is not None:
            self.entries.move_to_end(name)
            self.hits += 1
            return e[0]
        self.misses += 1
        flat = self.store.load(name)
        self._insert(name, flat, False)
        return flat

    def put(self, name: str, flat: dict, dirty: bool = True) -> None:
        old = self.entries.pop(name, None)
        if old is not None:
            self.total -= old[1]
        self._insert(name, flat, dirty)

    def _insert(self, name: str, flat: dict, dirty: bool) -> None:
        nb = nbytes(flat)
        self.entries[name] = [flat, nb, dirty]
        self.total += nb
        self._evict(keep=name)

    def _evict(self, keep: str | None = None) -> None:
        while self.total > self.budget:
            victim = next((n for n in self.entries if n != keep), None)
            if victim is None:
                break
            flat, nb, dirty = self.entries.pop(victim)
            self.total -= nb
            if dirty:
                self.store.save(victim, flat)

    def release(self, name: str) -> None:
        """Signal that ``name`` is no longer in use; evict if over budget."""
        if name in self.entries:
            self._evict(keep=None)

    def discard(self, name: str) -> None:
        """Drop an entry without writing it (it is about to be replaced)."""
        e = self.entries.pop(name, None)
        if e is not None:
            self.total -= e[1]

    def flush(self) -> None:
        for name, e in self.entries.items():
            if e[2]:
                self.store.save(name, e[0])
                e[2] = False

    def clear(self) -> None:
        self.flush()
        self.entries.clear()
        self.total = 0
