"""The out-of-core training engine.

One training step:

1. Forward: stream stages from disk in order, keeping only each stage's input
   activation (small) and never more than one stage's weights in memory.
2. Loss at the head, which yields the gradient with respect to its input.
3. Backward: stream stages in reverse. Each stage recomputes its own forward
   from the saved input, takes gradients for its weights and its input, applies
   the optimizer update immediately, and hands the input gradient down.

The result is mathematically the same gradient as ordinary backpropagation.
"""

from __future__ import annotations

import time
import zlib
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from .lora import LoRAConfig, init_adapter, wrap_lora
from .optim import OptConfig, apply_update, clip_scale, lr_at, update_one
from .stages import flat
from .store import BlockCache, ShardStore, nbytes, streamable


def stages_from_manifest(manifest: dict) -> list:
    arch = manifest.get("arch")
    if arch == "native":
        from .model import Config, build_stages
        return build_stages(Config.from_dict(manifest["config"]))
    if arch == "mlx_lm":
        from .bridge import build_stages
        return build_stages(manifest)
    raise ValueError(f"Unknown architecture '{arch}'")


class _Acts:
    """Holds each stage's input micro-batches between the forward and backward passes."""

    def __init__(self, mode: str, directory: Path):
        self.mode = mode
        self.dir = directory
        self.mem = {}
        self.count = {}
        if mode == "disk":
            self.dir.mkdir(parents=True, exist_ok=True)

    def put(self, i: int, hs: list) -> None:
        if self.mode == "disk":
            for j, a in enumerate(hs):
                mx.save(str(self.dir / f"{i}_{j}.npy"), a)
            self.count[i] = len(hs)
        else:
            self.mem[i] = hs

    def get(self, i: int, consume: bool = True) -> list:
        if self.mode != "disk":
            return self.mem.pop(i) if consume else self.mem[i]
        out = []
        for j in range(self.count[i]):
            p = self.dir / f"{i}_{j}.npy"
            a = mx.load(str(p))
            mx.eval(a)
            if consume:
                p.unlink()
            out.append(a)
        return out


class Trainer:
    def __init__(self, root, mode: str = "full", opt: OptConfig | None = None,
                 lora: LoRAConfig | None = None, cache_gb: float = 0.0,
                 checkpoint_every: int = 1, activations: str = "memory",
                 prefetch: bool = True, inplace: bool = False, durable: bool = False,
                 free_after_use: bool = True):
        if mode not in ("full", "lora"):
            raise ValueError("mode must be 'full' or 'lora'")
        self.root = Path(root)
        self.mode = mode
        self.store = ShardStore(root, inplace=inplace, durable=durable)
        man = self.store.manifest
        if opt is not None:
            self.opt = opt
        elif "opt" in man:
            self.opt = OptConfig(**man["opt"])
        else:
            self.opt = OptConfig()
        self.stages = stages_from_manifest(man)
        self.head = self.stages[-1]
        self.cache = BlockCache(self.store, int(cache_gb * (1 << 30)))
        self.checkpoint_every = max(1, int(checkpoint_every))
        self.activations = activations
        self.prefetch = prefetch
        self.free_after_use = free_after_use
        self.step = int(man.get("step", 0))
        self._skel = {}
        self._ph = mx.array(0.0)
        self._dirty = False
        self.reduce = None          # extension point: (tag, grads) -> pooled grads (multi-device editions)
        self._dry = False           # first pass of global clipping: measure, do not update
        self._norm2 = 0.0
        self._gscale = None
        self._snap = None
        self.experts_used = 0
        self.experts_total = 0
        self.last = {}

        self.lora = None
        self.lora_paths: dict[str, tuple] = {}
        self.adapters: dict = {}
        self.adapter_state: dict = {}
        self.adapter_t = 0
        self.first_bw = 0
        if mode == "lora":
            self._setup_lora(lora, man)

    # ---- LoRA ------------------------------------------------------------
    def _setup_lora(self, lora, man) -> None:
        saved = man.get("lora")
        if saved and self.store.exists("adapters"):
            self.lora = LoRAConfig(**saved)
            self.adapters = dict(self.store.load("adapters"))
            if self.store.exists("adapters.opt"):
                st = dict(self.store.load("adapters.opt"))
                self.adapter_t = int(st.pop("__t").item()) if "__t" in st else 0
                self.adapter_state = st
        else:
            self.lora = lora or LoRAConfig()
        adaptable = [s for s in self.stages if s.adaptable]
        if self.lora.num_layers and self.lora.num_layers > 0:
            adaptable = adaptable[-self.lora.num_layers:]
        for s in adaptable:
            paths = tuple(self.lora.targets) if self.lora.targets else tuple(s.lora_default)
            if paths:
                self.lora_paths[s.name] = paths
        if not self.lora_paths:
            raise ValueError("No LoRA targets found in this model")
        names = [s.name for s in self.stages]
        self.first_bw = min(names.index(n) for n in self.lora_paths)

    # ---- module binding --------------------------------------------------
    def _skeleton(self, skel_key, factory, lora_paths, flat_params):
        key = (skel_key, tuple(lora_paths))
        sk = self._skel.get(key)
        if sk is None:
            m = factory(flat_params)
            dims = {}
            if self.mode == "lora":
                m.freeze()
                if lora_paths:
                    dims = wrap_lora(m, lora_paths, self.lora.rank, self.lora.scale, optional=True)
            keys = {k for k, _ in tree_flatten(m.parameters())}
            sk = (m, keys, dims)
            self._skel[key] = sk
        return sk

    def bind(self, shard: str, skel_key, factory, lora_paths=()):
        """Load a shard into its module skeleton and return the module."""
        fp = self.cache.get(shard)
        m, keys, dims = self._skeleton(skel_key, factory, lora_paths, fp)
        lp = set(dims)                     # the targets this block actually has
        items = []
        for k, v in fp.items():
            if lp:
                p, _, leaf = k.rpartition(".")
                if p in lp:
                    k = f"{p}.linear.{leaf}"
            items.append((k, v))
        for p in dims:
            ka, kb = f"{shard}/{p}.lora_a", f"{shard}/{p}.lora_b"
            if ka not in self.adapters:
                seed = zlib.crc32(f"{self.lora.seed}/{ka}".encode())
                a, b = init_adapter(*dims[p], self.lora.rank, mx.random.key(seed))
                self.adapters[ka], self.adapters[kb] = a, b
            items.append((f"{p}.lora_a", self.adapters[ka]))
            items.append((f"{p}.lora_b", self.adapters[kb]))
        got = {k for k, _ in items}
        if got != keys:
            missing, extra = sorted(keys - got)[:5], sorted(got - keys)[:5]
            raise ValueError(f"Shard '{shard}' does not match its module "
                             f"(missing {missing}, unexpected {extra})")
        m.update(tree_unflatten(items))
        return m

    def _unbind(self, m) -> None:
        m.update(tree_map(lambda _: self._ph, m.parameters()))

    def release(self, shard: str, m, unbind: bool = True) -> None:
        if unbind:
            self._unbind(m)
        self.cache.release(shard)
        if self.free_after_use:
            mx.clear_cache()

    def note_experts(self, used: int, total: int) -> None:
        self.experts_used += used
        self.experts_total += total

    # ---- optimizer -------------------------------------------------------
    def apply(self, shard: str, m, g: dict) -> None:
        """Apply one optimizer update to the weights bound in ``m``.

        ``g`` is a flat dict of gradients; it is consumed so that gradient
        memory is released tensor by tensor."""
        if self.reduce is not None:
            g = self.reduce(shard + ("#dry" if self._dry else ""), g)
        if not g:
            return
        if self._dry:
            self._norm2 += float(sum(mx.sum(mx.square(v.astype(mx.float32))) for v in g.values()).item())
            return
        if self._gscale is not None:
            g = {k: v * self._gscale for k, v in g.items()}
        t = self.step + 1
        lr = lr_at(self.opt, t)
        per_shard = self.opt.clip_mode == "shard"
        self._dirty = True
        if self.mode == "lora":
            p = {f"{shard}/{k}": self.adapters[f"{shard}/{k}"] for k in g}
            g2 = {f"{shard}/{k}": v for k, v in g.items()}
            st = {}
            for k in p:
                for pre in ("m:", "v:"):
                    if pre + k in self.adapter_state:
                        st[pre + k] = self.adapter_state[pre + k]
            new_p, new_s = apply_update(self.opt, lr, self.adapter_t + 1, p, g2, st, clip=per_shard)
            self.adapters.update(new_p)
            self.adapter_state.update(new_s)
            return
        all_p = flat(m.parameters())
        self._unbind(m)
        self.cache.discard(shard)
        st_name = shard + ".opt"
        adam = self.opt.kind == "adamw"
        state, tt, last = {}, 1, 0
        if adam and self.cache.exists(st_name):
            if self.cache.cached(st_name):
                state = dict(self.cache.get(st_name))
                self.cache.discard(st_name)
            else:
                # read moments lazily so they pass through memory one tensor at a time
                state = dict(self.store.load(st_name, lazy=True))
            if "__t" in state:
                tt = int(state.pop("__t").item()) + 1
            if "__g" in state:
                last = int(state.pop("__g").item())
        # A shard that sat out some steps (an expert no token routed to) gets the
        # weight decay it missed before this update.
        gap = (t - 1 - last) if adam else 0
        catch_up = (1 - lr * self.opt.weight_decay) ** gap if (gap > 0 and self.opt.weight_decay) else None

        def decayed(k, p):
            if catch_up is not None and k in g and p.ndim >= self.opt.decay_min_ndim:
                return p * catch_up
            return p

        need = nbytes(all_p) * (3 if adam else 1)
        if need <= self.cache.budget or not streamable(all_p):
            # Fits in the cache: update in memory, write back on eviction or checkpoint.
            if catch_up is not None:
                all_p = {k: decayed(k, p) for k, p in all_p.items()}
            _, new_s = apply_update(self.opt, lr, tt, all_p, g, state, clip=per_shard)
            self.cache.put(shard, all_p)
            if adam:
                new_s["__t"] = mx.array(tt, dtype=mx.int32)
                new_s["__g"] = mx.array(t, dtype=mx.int32)
                self.cache.put(st_name, new_s)
                self.cache.release(st_name)
            return
        # Does not fit: compute each tensor, append it to the new shard, drop it.
        scale = clip_scale(self.opt, g) if per_shard else None
        wp = self.store.writer(shard, [(k, v.dtype, v.shape) for k, v in all_p.items()])
        ws = None
        if adam:
            layout = []
            for k in all_p:
                if k in g:
                    layout += [("m:" + k, mx.float32, all_p[k].shape), ("v:" + k, mx.float32, all_p[k].shape)]
            layout += [("__t", mx.int32, ()), ("__g", mx.int32, ())]
            ws = self.store.writer(st_name, layout)
        for k in list(all_p.keys()):
            p = all_p.pop(k)
            gk = g.pop(k, None)
            if gk is None:
                wp.write(k, p)
                continue
            if scale is not None:
                gk = gk * scale.astype(gk.dtype)
            if catch_up is not None and p.ndim >= self.opt.decay_min_ndim:
                p = p * catch_up
            new_p, mm, vv = update_one(self.opt, lr, tt, p, gk,
                                       state.pop("m:" + k, None), state.pop("v:" + k, None))
            wp.write(k, new_p)
            if ws is not None:
                ws.write("m:" + k, mm)
                ws.write("v:" + k, vv)
            del p, gk, new_p, mm, vv
        wp.close()
        if ws is not None:
            ws.write("__t", mx.array(tt, dtype=mx.int32))
            ws.write("__g", mx.array(t, dtype=mx.int32))
            ws.close()

    # ---- passes ----------------------------------------------------------
    def _prefetch(self, i: int, with_opt: bool = False) -> None:
        if not self.prefetch or i < 0 or i >= len(self.stages):
            return
        for n in self.stages[i].prefetch_names():
            if not self.cache.cached(n) and self.store.exists(n):
                self.store.prefetch(n)
            if with_opt and self.mode == "full":
                o = n + ".opt"
                if not self.cache.cached(o) and self.store.exists(o):
                    self.store.prefetch(o)

    def _forward(self, xs: list, keep: bool):
        acts = _Acts(self.activations if keep else "memory", self.root / "_acts")
        hs = xs
        for i, st in enumerate(self.stages[:-1]):
            if keep and i >= self.first_bw:
                acts.put(i, hs)
            self._prefetch(i + 1)
            hs = st.forward(self, hs)
        return hs, acts

    def _backward(self, hs, ys, acts, scale: float, consume: bool) -> list:
        losses, cots = self.head.loss(self, hs, ys, train=True, scale=scale)
        for i in range(len(self.stages) - 2, self.first_bw - 1, -1):
            self._prefetch(i - 1, with_opt=True)
            cots = self.stages[i].backward(self, acts.get(i, consume), cots,
                                           need_input_grad=i > self.first_bw)
        return losses

    def train_step(self, x, y=None, total: int | None = None) -> float:
        """One optimizer step.

        ``train_step(x, y)`` trains on one batch. ``train_step([(x1, y1), (x2, y2), ...])``
        runs several micro-batches through each block while it is loaded and
        applies one update, exactly as if they were one large batch.

        ``total`` is the number of micro-batches in the whole step when this
        device holds only some of them (multi-device editions)."""
        t0 = time.perf_counter()
        io0 = self.store.stats.snapshot()
        batches = x if y is None else [(x, y)]
        xs = [mx.array(b[0]) for b in batches]
        ys = [mx.array(b[1]) for b in batches]
        total = total or len(xs)
        scale = 1.0 / total
        hs, acts = self._forward(xs, keep=True)
        t_fwd = time.perf_counter()
        self._gscale = None
        if self.opt.clip and self.opt.clip_mode == "global":
            # Pass 1 measures the whole-model gradient norm without updating anything.
            self._dry, self._norm2 = True, 0.0
            try:
                self._backward(hs, ys, acts, scale, consume=False)
            finally:
                self._dry = False
            norm = self._norm2 ** 0.5
            self._gscale = min(1.0, self.opt.clip / (norm + 1e-12))
        losses = self._backward(hs, ys, acts, scale, consume=True)
        self._gscale = None
        del hs
        loss = sum(losses) / len(losses) if losses else float("nan")
        self.step += 1
        if self.mode == "lora":
            self.adapter_t += 1
            mx.eval(list(self.adapters.values()) + list(self.adapter_state.values()))
        if self.step % self.checkpoint_every == 0:
            self.checkpoint()
        t1 = time.perf_counter()
        io1 = self.store.stats.snapshot()
        self.last = {
            "step": self.step, "loss": loss, "loss_sum": sum(losses), "micro_batches": len(xs),
            "seconds": t1 - t0, "forward_s": t_fwd - t0,
            "tokens": int(sum(a.size for a in xs)), "read_bytes": io1["bytes_read"] - io0["bytes_read"],
            "written_bytes": io1["bytes_written"] - io0["bytes_written"],
            "read_s": io1["read_s"] - io0["read_s"], "write_s": io1["write_s"] - io0["write_s"],
        }
        return loss

    def eval_many(self, batches) -> float:
        """Mean loss over ``[(x, y), ...]`` (forward only)."""
        total = 0.0
        for x, y in batches:
            total += self.eval_loss(x, y)
        return total / max(1, len(batches))

    def eval_loss(self, x, y) -> float:
        hs, _ = self._forward([mx.array(x)], keep=False)
        losses, _ = self.head.loss(self, hs, [mx.array(y)], train=False)
        return losses[0]

    def logits(self, x):
        hs, _ = self._forward([mx.array(x)], keep=False)
        return self.head.logits(self, hs[0])

    def generate(self, ids: list, max_new: int, temperature: float = 0.0, seed: int = 0,
                 stop=None, on_token=None, return_logits: bool = False):
        """Generate with a key/value cache: the prompt is processed once, then each
        new token costs one pass through the model (one streamed read of it)."""
        import numpy as np
        rng = np.random.default_rng(seed)
        caches = [st.new_cache() if getattr(st, "new_cache", None) else None for st in self.stages[:-1]]
        out, seen = list(ids), []
        x = mx.array([ids])
        for _ in range(max_new):
            h = x
            for st, c in zip(self.stages[:-1], caches):
                h = st.decode(self, h, c)
            lg = self.head.logits(self, h[:, -1:])[0, -1].astype(mx.float32)
            if return_logits:
                seen.append(lg)
            if temperature <= 0:
                nxt = int(mx.argmax(lg).item())
            else:
                p = np.array(mx.softmax(lg / temperature))
                nxt = int(rng.choice(len(p), p=p / p.sum()))
            out.append(nxt)
            if on_token:
                on_token(nxt)
            if stop is not None and nxt in stop:
                break
            x = mx.array([[nxt]])
        return (out, seen) if return_logits else out

    # ---- persistence -----------------------------------------------------
    def snapshot(self) -> None:
        """Remember the in-memory state so an unfinished step can be undone."""
        self._snap = (self.step, dict(self.adapters), dict(self.adapter_state), self.adapter_t)

    def abort(self) -> None:
        """Undo everything since the last commit (and ``snapshot``)."""
        self.store.rollback()
        for name in [n for n, e in self.cache.entries.items() if e[2]]:
            self.cache.discard(name)
        for m, _, _ in self._skel.values():
            self._unbind(m)
        if self._snap is not None:
            self.step, self.adapters, self.adapter_state, self.adapter_t = self._snap
        self._dry, self._gscale, self._dirty = False, None, False
        mx.clear_cache()

    def checkpoint(self, extra: dict | None = None) -> None:
        self.cache.flush()
        updates = {"step": self.step, "opt": self.opt.to_dict(), "updated": time.time(), **(extra or {})}
        if self.mode == "lora":
            self.store.save("adapters", self.adapters)
            if self.adapter_state:
                st = dict(self.adapter_state)
                st["__t"] = mx.array(self.adapter_t, dtype=mx.int32)
                self.store.save("adapters.opt", st)
            updates["lora"] = self.lora.to_dict()
        self.store.commit(updates)
        self._dirty = False

    def close(self) -> None:
        if self._dirty or self.store.pending:
            self.checkpoint()
        self.cache.entries.clear()
        self.cache.total = 0
        mx.clear_cache()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
