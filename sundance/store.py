"""On-disk shard store with transactional commits, plus a memory-budgeted cache.

A model is a directory of safetensors "shards" (one per block, expert, or
optimizer-state group). Training never needs the whole model in memory: shards
are loaded one at a time, updated, and written back.

Crash safety: updated shards are written as ``<name>.next.safetensors`` and only
become live when ``commit()`` runs. ``commit()`` writes a journal first, so a
crash at any point either rolls the whole transaction forward or discards it.
"""

from __future__ import annotations

import json
import os
import queue
import struct
import threading
import time
from collections import OrderedDict
from pathlib import Path

FORMAT_VERSION = 1
MANIFEST = "sundance.json"
JOURNAL = "COMMIT.json"


def nbytes(flat: dict) -> int:
    return sum(v.nbytes for v in flat.values())


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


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
        self.order = [k for k, _, _ in layout]
        self.sizes = {}
        header, off = {}, 0
        table = _st_dtypes()
        for k, dtype, shape in layout:
            n = dtype.size
            for d in shape:
                n *= d
            header[k] = {"dtype": table[dtype], "shape": list(shape), "data_offsets": [off, off + n]}
            self.sizes[k] = n
            off += n
        blob = json.dumps(header, separators=(",", ":")).encode()
        blob += b" " * ((8 - len(blob) % 8) % 8)
        self.t0 = time.perf_counter()
        self.f = open(self.tmp, "wb")
        self.f.write(struct.pack("<Q", len(blob)))
        self.f.write(blob)
        self.i = 0

    def write(self, key: str, arr) -> None:
        import mlx.core as mx
        if key != self.order[self.i]:
            raise ValueError(f"expected tensor '{self.order[self.i]}', got '{key}'")
        mx.eval(arr)
        view = memoryview(arr).cast("B") if arr.ndim else memoryview(bytes(memoryview(arr)))
        if view.nbytes != self.sizes[key]:
            raise ValueError(f"tensor '{key}' has the wrong size")
        self.f.write(view)
        self.i += 1

    def close(self) -> None:
        if self.i != len(self.order):
            raise ValueError("not all tensors were written")
        self.f.flush()
        if self.store.durable:
            os.fsync(self.f.fileno())
        self.f.close()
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
        self._prefetch_q: queue.Queue | None = None
        if create:
            if (self.root / MANIFEST).exists():
                raise FileExistsError(f"{self.root} already holds a Sundance model")
            self.dir.mkdir(parents=True, exist_ok=True)
            self.manifest = {"format": FORMAT_VERSION, "step": 0}
        else:
            if not (self.root / MANIFEST).exists():
                raise FileNotFoundError(f"No Sundance model at {self.root}")
            self.recovered = self.recover()
            with open(self.root / MANIFEST) as f:
                self.manifest = json.load(f)
            if self.manifest.get("format") != FORMAT_VERSION:
                raise ValueError("Unsupported Sundance store format")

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
        _atomic_json(self.root / MANIFEST, self.manifest)

    def commit(self, updates: dict | None = None) -> None:
        new_manifest = {**self.manifest, **(updates or {})}
        names = sorted(self.pending)
        if names:
            _atomic_json(self.root / JOURNAL, {"manifest": new_manifest, "names": names})
            for n in names:
                os.replace(self._next(n), self._final(n))
        self.manifest = new_manifest
        self.write_manifest()
        if names:
            os.remove(self.root / JOURNAL)
        self.pending.clear()

    def rollback(self) -> None:
        for n in list(self.pending):
            p = self._next(n)
            if p.exists():
                p.unlink()
        self.pending.clear()

    def recover(self) -> str:
        """Bring the directory to a consistent state after a crash."""
        journal = self.root / JOURNAL
        action = "clean"
        if journal.exists():
            with open(journal) as f:
                j = json.load(f)
            for n in j["names"]:
                if self._next(n).exists():
                    os.replace(self._next(n), self._final(n))
            _atomic_json(self.root / MANIFEST, j["manifest"])
            os.remove(journal)
            action = "rolled_forward"
        stale = list(self.dir.glob("*.next.safetensors")) + list(self.dir.glob("*.tmp.safetensors"))
        for p in stale:
            p.unlink()
            if action == "clean":
                action = "rolled_back"
        return action

    # ---- read-ahead ------------------------------------------------------
    def prefetch(self, name: str) -> None:
        """Warm the OS page cache for a shard on a background thread."""
        if self._prefetch_q is None:
            self._prefetch_q = queue.Queue(maxsize=4)
            threading.Thread(target=self._prefetch_loop, daemon=True).start()
        try:
            self._prefetch_q.put_nowait(str(self._live(name)))
        except queue.Full:
            pass

    def _prefetch_loop(self) -> None:
        while True:
            path = self._prefetch_q.get()
            try:
                with open(path, "rb", buffering=0) as f:
                    if hasattr(os, "posix_fadvise"):
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_WILLNEED)
                    else:
                        buf = bytearray(8 << 20)
                        while f.readinto(buf):
                            pass
            except OSError:
                pass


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
