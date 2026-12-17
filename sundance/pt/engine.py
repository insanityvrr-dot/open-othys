"""The out-of-core training engine on PyTorch (one device: a CUDA GPU, Apple MPS, or CPU).

The algorithm is the same as the MLX engine (see docs/DESIGN.md):

1. Forward: stream stages from disk in order; keep each stage's input, drop its weights.
2. Loss at the head, giving the gradient with respect to the head's input.
3. Backward: stream stages in reverse; each recomputes its forward from the saved
   input, takes gradients for its weights and its input, updates its weights at
   once and hands the input gradient down.

Shards, optimizer state and adapters use the same files and names as the MLX
backend, so a model can move between a Mac and a Windows/Linux GPU machine.
"""

from __future__ import annotations

import math
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from ..config import Config
from ..edition import check_single_device
from ..lora import LoRAConfig
from ..optim import OptConfig, lr_at
from ..store import nbytes
from . import model as M
from .store import BlockCache, TorchShardStore

LORA_DEFAULT = ("attn.q", "attn.v")


def pick_device(device: str | None = None) -> torch.device:
    """One device only: a named one, else the first CUDA GPU, else Apple MPS, else CPU."""
    if device and device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- stages

class Dense:
    def __init__(self, name, factory, kind, takes_tokens=False, adaptable=False):
        self.name, self.factory, self.kind = name, factory, kind
        self.takes_tokens, self.adaptable = takes_tokens, adaptable


class HeadSt(Dense):
    pass


class MoE:
    def __init__(self, name, core_factory, expert_factory, n_experts, top_k):
        self.name, self.core_factory, self.expert_factory = name, core_factory, expert_factory
        self.n_experts, self.top_k = n_experts, top_k
        self.adaptable = self.takes_tokens = False

    def expert_name(self, e):
        return f"{self.name}.expert_{int(e):04d}"


def build_stages(cfg: Config) -> list:
    st = [Dense("embed", lambda: M.Embed(cfg), "embed", takes_tokens=True)]
    for i in range(cfg.n_layers):
        if cfg.n_experts:
            st.append(Dense(f"block_{i:04d}.attn", lambda: M.AttnBlock(cfg), "attn", adaptable=True))
            st.append(MoE(f"block_{i:04d}.moe", lambda: M.MoECore(cfg), lambda: M.MLP(cfg.d_model, cfg.d_ff),
                          cfg.n_experts, cfg.top_k))
        else:
            st.append(Dense(f"block_{i:04d}", lambda: M.Block(cfg), "block", adaptable=True))
    st.append(HeadSt("head", lambda: M.Head(cfg), "head"))
    return st


def create(root, cfg: Config, progress=None) -> TorchShardStore:
    """Initialise a new model on disk, one shard at a time (same files as the MLX backend)."""
    store = TorchShardStore(root, create=True)
    stages = build_stages(cfg)

    def save(name, module, seed):
        g = torch.Generator().manual_seed(seed)
        M.init_like_mlx(module, g)
        store.save_direct(name, {k: v.detach() for k, v in module.state_dict().items()})

    for i, st in enumerate(stages):
        seed = cfg.seed * 100003 + i
        if isinstance(st, MoE):
            save(st.name, st.core_factory(), seed)
            for e in range(st.n_experts):
                save(st.expert_name(e), st.expert_factory(), seed * 1000 + e + 1)
        else:
            save(st.name, st.factory(), seed)
        if progress:
            progress(i + 1, len(stages))
    store.manifest.update({"arch": "native", "config": cfg.to_dict(), "step": 0})
    store.write_manifest()
    return store


# --------------------------------------------------------------------------- LoRA

class LoRALinear(nn.Module):
    """Names and shapes match the MLX backend: lora_a (in, r), lora_b (r, out)."""

    def __init__(self, linear: nn.Linear, rank: int, scale: float):
        super().__init__()
        self.linear = linear
        self.scale = scale
        self.lora_a = nn.Parameter(torch.empty(linear.in_features, rank, device=linear.weight.device))
        self.lora_b = nn.Parameter(torch.empty(rank, linear.out_features, device=linear.weight.device))

    def forward(self, x):
        y = self.linear(x)
        return y + (self.scale * ((x @ self.lora_a.to(x.dtype)) @ self.lora_b.to(x.dtype))).to(y.dtype)


def _wrap_lora(module: nn.Module, paths, rank, scale) -> dict:
    named = dict(module.named_modules())
    dims = {}
    for p in paths:
        lin = named.get(p)
        if not isinstance(lin, nn.Linear):
            continue
        parent_name, _, leaf = p.rpartition(".")
        parent = named[parent_name] if parent_name else module
        setattr(parent, leaf, LoRALinear(lin, rank, scale))
        dims[p] = (lin.in_features, lin.out_features)
    return dims


# --------------------------------------------------------------------------- optimizer

def update_one(cfg: OptConfig, lr: float, t: int, p, g, m=None, v=None):
    """Same update rule as the MLX backend (and torch.optim.AdamW)."""
    decay = cfg.weight_decay if (cfg.weight_decay and p.ndim >= cfg.decay_min_ndim) else 0.0
    if cfg.kind == "sgd":
        if decay:
            p = p * (1 - lr * decay)
        return (p - lr * g).to(p.dtype), None, None
    if cfg.kind != "adamw":
        raise ValueError(f"Unknown optimizer {cfg.kind}")
    g = g.float()
    m = (1 - cfg.beta1) * g if m is None else cfg.beta1 * m + (1 - cfg.beta1) * g
    v = (1 - cfg.beta2) * g * g if v is None else cfg.beta2 * v + (1 - cfg.beta2) * g * g
    c1 = lr / (1 - cfg.beta1 ** t)
    c2 = 1.0 / math.sqrt(1 - cfg.beta2 ** t)
    if decay:
        p = p * (1 - lr * decay)
    return (p - (c1 * m) / (v.sqrt() * c2 + cfg.eps)).to(p.dtype), m, v


# --------------------------------------------------------------------------- trainer

class Trainer:
    def __init__(self, root, mode: str = "full", opt: OptConfig | None = None, lora: LoRAConfig | None = None,
                 cache_gb: float = 0.0, checkpoint_every: int = 1, device: str | None = None,
                 activations: str = "device", inplace: bool = False, durable: bool = False,
                 prefetch: bool = True):
        if mode not in ("full", "lora"):
            raise ValueError("mode must be 'full' or 'lora'")
        check_single_device()
        self.prefetch = prefetch
        self.root = Path(root)
        self.mode = mode
        self.store = TorchShardStore(root, inplace=inplace, durable=durable)
        man = self.store.manifest
        if man.get("arch") != "native":
            raise ValueError("The PyTorch backend trains Sundance's own models (`sundance init`). Models imported "
                             "from mlx-lm need the MLX backend.")
        self.cfg = Config.from_dict(man["config"])
        self.opt = opt if opt is not None else (OptConfig(**man["opt"]) if "opt" in man else OptConfig())
        self.device = pick_device(device)
        self.stages = build_stages(self.cfg)
        self.head = self.stages[-1]
        self.cache = BlockCache(self.store, int(cache_gb * (1 << 30)))
        self.checkpoint_every = max(1, int(checkpoint_every))
        self.act_device = self.device if activations == "device" else torch.device("cpu")
        self.step = int(man.get("step", 0))
        self._skel = {}
        self._dirty = False
        self._dry, self._norm2, self._gscale = False, 0.0, None
        self.experts_used = self.experts_total = 0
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
    def _setup_lora(self, lora, man):
        saved = man.get("lora")
        if saved and self.store.exists("adapters"):
            self.lora = LoRAConfig(**saved)
            self.adapters = {k: v.to(self.device) for k, v in self.store.load("adapters").items()}
            if self.store.exists("adapters.opt"):
                st = dict(self.store.load("adapters.opt"))
                self.adapter_t = int(st.pop("__t").item()) if "__t" in st else 0
                self.adapter_state = {k: v.to(self.device) for k, v in st.items()}
        else:
            self.lora = lora or LoRAConfig()
        adaptable = [s for s in self.stages if s.adaptable]
        if self.lora.num_layers and self.lora.num_layers > 0:
            adaptable = adaptable[-self.lora.num_layers:]
        for s in adaptable:
            paths = tuple(self.lora.targets) if self.lora.targets else LORA_DEFAULT
            self.lora_paths[s.name] = paths
        if not self.lora_paths:
            raise ValueError("No LoRA targets found in this model")
        names = [s.name for s in self.stages]
        self.first_bw = min(names.index(n) for n in self.lora_paths)

    # ---- binding -----------------------------------------------------------
    def _skeleton(self, kind, factory, lora_paths):
        key = (kind, tuple(lora_paths))
        if key not in self._skel:
            with torch.device("meta"):
                m = factory()
            dims = _wrap_lora(m, lora_paths, self.lora.rank, self.lora.scale) if (lora_paths and self.lora) else {}
            self._skel[key] = (m, dims)
        return self._skel[key]

    def _bind(self, shard, kind, factory, lora_paths=()):
        """-> (skeleton module, parameters on the device, names of the trainable ones)."""
        flat = self.cache.get(shard)
        m, dims = self._skeleton(kind, factory, lora_paths)
        params = {}
        for k, v in flat.items():
            p, _, leaf = k.rpartition(".")
            if p in dims:
                k = f"{p}.linear.{leaf}"
            params[k] = v.to(self.device, non_blocking=True)
        train = []
        for p, (din, dout) in dims.items():
            ka, kb = f"{shard}/{p}.lora_a", f"{shard}/{p}.lora_b"
            if ka not in self.adapters:
                g = torch.Generator().manual_seed(zlib.crc32(f"{self.lora.seed}/{ka}".encode()))
                s = 1 / math.sqrt(din)
                self.adapters[ka] = ((torch.rand(din, self.lora.rank, generator=g) * 2 - 1) * s).to(self.device)
                self.adapters[kb] = torch.zeros(self.lora.rank, dout, device=self.device)
            params[f"{p}.lora_a"], params[f"{p}.lora_b"] = self.adapters[ka], self.adapters[kb]
            train += [f"{p}.lora_a", f"{p}.lora_b"]
        if self.mode == "full":
            train = list(params)
        return m, params, train

    def _bind_stage(self, st):
        return self._bind(st.name, st.kind, st.factory, self.lora_paths.get(st.name, ()))

    def _release(self, shard):
        self.cache.release(shard)

    # ---- optimizer ---------------------------------------------------------
    def apply(self, shard: str, params: dict, g: dict) -> None:
        """One optimizer update; ``params`` are the bound tensors, ``g`` gradients by the same names."""
        if not g:
            return
        if self._dry:
            self._norm2 += float(sum((v.float() ** 2).sum() for v in g.values()))
            return
        if self._gscale is not None:
            g = {k: v * self._gscale for k, v in g.items()}
        t = self.step + 1
        lr = lr_at(self.opt, t)
        if self.opt.clip and self.opt.clip_mode == "shard":
            norm = math.sqrt(float(sum((v.float() ** 2).sum() for v in g.values())))
            sc = min(1.0, self.opt.clip / (norm + 1e-12))
            g = {k: v * sc for k, v in g.items()}
        self._dirty = True
        if self.mode == "lora":
            for k, gk in g.items():
                key = f"{shard}/{k}"
                p, m, v = update_one(self.opt, lr, self.adapter_t + 1, self.adapters[key], gk,
                                     self.adapter_state.get("m:" + key), self.adapter_state.get("v:" + key))
                self.adapters[key] = p.detach()
                if m is not None:
                    self.adapter_state["m:" + key], self.adapter_state["v:" + key] = m.detach(), v.detach()
            return
        st_name = shard + ".opt"
        adam = self.opt.kind == "adamw"
        state, tt, last = {}, 1, 0
        if adam and self.cache.exists(st_name):
            state = dict(self.cache.get(st_name))
            self.cache.discard(st_name)
            if "__t" in state:
                tt = int(state.pop("__t").item()) + 1
            if "__g" in state:
                last = int(state.pop("__g").item())
        gap = (t - 1 - last) if adam else 0
        catch_up = (1 - lr * self.opt.weight_decay) ** gap if (gap > 0 and self.opt.weight_decay) else None
        new_p, new_s = {}, {}
        for k, p in params.items():
            gk = g.get(k)
            if gk is None:
                new_p[k] = p.detach().cpu()
                continue
            if catch_up is not None and p.ndim >= self.opt.decay_min_ndim:
                p = p * catch_up
            m0 = state.get("m:" + k)
            v0 = state.get("v:" + k)
            p2, m, v = update_one(self.opt, lr, tt, p.detach(),
                                  gk, None if m0 is None else m0.to(self.device),
                                  None if v0 is None else v0.to(self.device))
            new_p[k] = p2.cpu()
            if m is not None:
                new_s["m:" + k], new_s["v:" + k] = m.cpu(), v.cpu()
        self.cache.discard(shard)
        self.cache.put(shard, new_p)
        if adam:
            new_s["__t"] = torch.tensor(tt, dtype=torch.int32)
            new_s["__g"] = torch.tensor(t, dtype=torch.int32)
            self.cache.put(st_name, new_s)
            self.cache.release(st_name)

    # ---- dense stages --------------------------------------------------------
    def _forward_dense(self, st, xs):
        m, params, _ = self._bind_stage(st)
        with torch.no_grad():
            ys = [functional_call(m, params, (x.to(self.device),)) for x in xs]
        self._release(st.name)
        return ys

    def _backward_dense(self, st, xs, cots, need_input_grad):
        m, params, train = self._bind_stage(st)
        want_h = need_input_grad and not st.takes_tokens
        acc, ghs = {k: None for k in train}, []
        for x, cot in zip(xs, cots):
            p = {k: (v.detach().requires_grad_(True) if k in acc else v) for k, v in params.items()}
            xin = x.to(self.device)
            if want_h:
                xin = xin.detach().requires_grad_(True)
            targets = [p[k] for k in train] + ([xin] if want_h else [])
            if not targets:
                ghs.append(None)
                continue
            with torch.enable_grad():
                y = functional_call(m, p, (xin,))
                grads = torch.autograd.grad(y, targets, grad_outputs=cot.to(self.device, y.dtype))
            for k, gk in zip(train, grads):
                acc[k] = gk if acc[k] is None else acc[k] + gk
            ghs.append(grads[-1].detach() if want_h else None)
        if train:
            self.apply(st.name, params, {k: v for k, v in acc.items() if v is not None})
        self._release(st.name)
        return ghs

    def _head_loss(self, xs, ys, train: bool, scale: float = 1.0):
        st = self.head
        m, params, names = self._bind_stage(st)
        names = names if train else []
        acc, losses, ghs = {k: None for k in names}, [], []
        for x, y in zip(xs, ys):
            y = y.to(self.device).long()
            keep = y >= 0
            sel = None if bool(keep.all()) else keep.nonzero(as_tuple=True)
            p = {k: (v.detach().requires_grad_(True) if k in acc else v) for k, v in params.items()}
            xin = x.to(self.device)
            if train:
                xin = xin.detach().requires_grad_(True)
            with torch.set_grad_enabled(train):
                h = xin[sel][None] if sel is not None else xin
                tgt = y[sel] if sel is not None else y.reshape(-1)
                lg = functional_call(m, p, (h,)).float()
                loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1)) * scale
                if train:
                    grads = torch.autograd.grad(loss, [p[k] for k in names] + [xin])
            losses.append(float(loss.detach()) / scale)
            if train:
                for k, gk in zip(names, grads):
                    acc[k] = gk if acc[k] is None else acc[k] + gk
                ghs.append(grads[-1].detach())
        if train and names:
            self.apply(st.name, params, {k: v for k, v in acc.items() if v is not None})
        self._release(st.name)
        return losses, ghs

    # ---- mixture of experts --------------------------------------------------
    def _moe_route(self, st, x2):
        m, params, _ = self._bind(st.name, "moe_core", st.core_factory)
        with torch.no_grad():
            xn, logits = functional_call(m, params, (x2,))
            idx = torch.topk(logits, st.top_k, dim=-1).indices
            gates = torch.softmax(torch.gather(logits, -1, idx).float(), dim=-1)
        return m, params, xn, idx, gates

    @staticmethod
    def _join(xs):
        d = xs[0].shape[-1]
        parts = [x.reshape(-1, d) for x in xs]
        return torch.cat(parts, 0), [p.shape[0] for p in parts]

    @staticmethod
    def _split(y2, sizes, like):
        out, o = [], 0
        for n, x in zip(sizes, like):
            out.append(y2[o:o + n].reshape(x.shape))
            o += n
        return out

    def _forward_moe(self, st, xs):
        xs = [x.to(self.device) for x in xs]
        x2, sizes = self._join(xs)
        _, _, xn, idx, gates = self._moe_route(st, x2)
        self._release(st.name)
        out = torch.zeros_like(x2)
        used = 0
        for e in torch.unique(idx).tolist():
            t, s = (idx == e).nonzero(as_tuple=True)
            m, params, _ = self._bind(st.expert_name(e), "moe_expert", st.expert_factory)
            with torch.no_grad():
                y = functional_call(m, params, (xn[t],)) * gates[t, s][:, None].to(x2.dtype)
            out.index_add_(0, t, y)
            self._release(st.expert_name(e))
            used += 1
        self.experts_used += used
        self.experts_total += st.n_experts
        return self._split(x2 + out, sizes, xs)

    def _backward_moe(self, st, xs, cots, need_input_grad):
        xs = [x.to(self.device) for x in xs]
        x2, sizes = self._join(xs)
        cot2, _ = self._join([c.to(self.device) for c in cots])
        core, cparams, xn, idx, gates = self._moe_route(st, x2)
        g_xn = torch.zeros(xn.shape, dtype=torch.float32, device=self.device)
        g_gates = torch.zeros(gates.shape, dtype=torch.float32, device=self.device)
        for e in torch.unique(idx).tolist():
            t, s = (idx == e).nonzero(as_tuple=True)
            m, params, train = self._bind(st.expert_name(e), "moe_expert", st.expert_factory)
            p = {k: (v.detach().requires_grad_(True) if self.mode == "full" else v) for k, v in params.items()}
            a = xn[t].detach().requires_grad_(True)
            gt = gates[t, s].detach().requires_grad_(True)
            with torch.enable_grad():
                y = functional_call(m, p, (a,)) * gt[:, None].to(a.dtype)
                tg = ([p[k] for k in train] if self.mode == "full" else []) + [a, gt]
                grads = torch.autograd.grad(y, tg, grad_outputs=cot2[t])
            g_xn.index_add_(0, t, grads[-2].float())
            g_gates.index_put_((t, s), grads[-1].float(), accumulate=True)
            if self.mode == "full":
                self.apply(st.expert_name(e), params, dict(zip(train, grads[:len(train)])))
            self._release(st.expert_name(e))
        ctrain = list(cparams) if self.mode == "full" else []
        p = {k: (v.detach().requires_grad_(True) if k in ctrain else v) for k, v in cparams.items()}
        h = x2.detach().requires_grad_(need_input_grad)
        tg = [p[k] for k in ctrain] + ([h] if need_input_grad else [])
        gh = None
        if tg:
            with torch.enable_grad():
                xn_, lg = functional_call(core, p, (h,))
                gt = torch.softmax(torch.gather(lg, -1, idx).float(), dim=-1)
                obj = (xn_.float() * g_xn).sum() + (gt * g_gates).sum() + (h.float() * cot2.float()).sum()
                grads = torch.autograd.grad(obj, tg)
            if ctrain:
                self.apply(st.name, cparams, dict(zip(ctrain, grads[:len(ctrain)])))
            if need_input_grad:
                gh = grads[-1].to(x2.dtype)
        self._release(st.name)
        return [None] * len(xs) if gh is None else self._split(gh, sizes, xs)

    # ---- passes --------------------------------------------------------------
    def _fwd(self, st, xs):
        return self._forward_moe(st, xs) if isinstance(st, MoE) else self._forward_dense(st, xs)

    def _bwd(self, st, xs, cots, need):
        if isinstance(st, MoE):
            return self._backward_moe(st, xs, cots, need)
        return self._backward_dense(st, xs, cots, need)

    def _prefetch(self, i: int, with_opt: bool = False) -> None:
        """Ask the Rust core to warm stage ``i``'s shards into the page cache
        while the current stage computes."""
        if not self.prefetch or i < 0 or i >= len(self.stages):
            return
        names = [self.stages[i].name]
        if with_opt and self.mode == "full":
            names.append(self.stages[i].name + ".opt")
        for n in names:
            if not self.cache.cached(n) and self.store.exists(n):
                self.store.prefetch(n)

    def _forward(self, xs, keep: bool):
        saved = {}
        hs = xs
        for i, st in enumerate(self.stages[:-1]):
            if keep and i >= self.first_bw:
                saved[i] = [h.to(self.act_device) for h in hs]
            self._prefetch(i + 1)
            hs = self._fwd(st, hs)
        return hs, saved

    def _backward(self, hs, ys, saved, scale, consume=True):
        self._prefetch(len(self.stages) - 2, with_opt=True)
        losses, cots = self._head_loss(hs, ys, train=True, scale=scale)
        for i in range(len(self.stages) - 2, self.first_bw - 1, -1):
            self._prefetch(i - 1, with_opt=True)
            inp = saved.pop(i) if consume else saved[i]
            cots = self._bwd(self.stages[i], inp, cots, need=i > self.first_bw)
        return losses

    def train_step(self, x, y=None) -> float:
        """``train_step(x, y)`` or ``train_step([(x1, y1), (x2, y2), ...])`` for micro-batches."""
        t0 = time.perf_counter()
        io0 = self.store.stats.snapshot()
        batches = x if y is None else [(x, y)]
        xs = [torch.as_tensor(np.asarray(b[0]), dtype=torch.long, device=self.device) for b in batches]
        ys = [torch.as_tensor(np.asarray(b[1]), dtype=torch.long, device=self.device) for b in batches]
        scale = 1.0 / len(xs)
        hs, saved = self._forward(xs, keep=True)
        t_fwd = time.perf_counter()
        self._gscale = None
        if self.opt.clip and self.opt.clip_mode == "global":
            self._dry, self._norm2 = True, 0.0
            try:
                self._backward(hs, ys, saved, scale, consume=False)
            finally:
                self._dry = False
            self._gscale = min(1.0, self.opt.clip / (math.sqrt(self._norm2) + 1e-12))
        losses = self._backward(hs, ys, saved, scale)
        self._gscale = None
        loss = sum(losses) / len(losses)
        self.step += 1
        if self.mode == "lora":
            self.adapter_t += 1
        if self.step % self.checkpoint_every == 0:
            self.checkpoint()
        t1 = time.perf_counter()
        io1 = self.store.stats.snapshot()
        self.last = {"step": self.step, "loss": loss, "loss_sum": sum(losses), "micro_batches": len(xs),
                     "seconds": t1 - t0, "forward_s": t_fwd - t0, "tokens": int(sum(a.numel() for a in xs)),
                     "read_bytes": io1["bytes_read"] - io0["bytes_read"],
                     "written_bytes": io1["bytes_written"] - io0["bytes_written"],
                     "read_s": io1["read_s"] - io0["read_s"], "write_s": io1["write_s"] - io0["write_s"]}
        return loss

    def eval_loss(self, x, y) -> float:
        xs = [torch.as_tensor(np.asarray(x), dtype=torch.long, device=self.device)]
        ys = [torch.as_tensor(np.asarray(y), dtype=torch.long, device=self.device)]
        hs, _ = self._forward(xs, keep=False)
        return self._head_loss(hs, ys, train=False)[0][0]

    def eval_many(self, batches) -> float:
        return sum(self.eval_loss(x, y) for x, y in batches) / max(1, len(batches))

    def logits(self, x):
        xs = [torch.as_tensor(np.asarray(x), dtype=torch.long, device=self.device)]
        hs, _ = self._forward(xs, keep=False)
        m, params, _ = self._bind_stage(self.head)
        with torch.no_grad():
            out = functional_call(m, params, (hs[0],))
        self._release(self.head.name)
        return out

    def generate(self, ids: list, max_new: int, temperature: float = 0.0, seed: int = 0, stop=None):
        """Simple generation (re-runs the sequence each token; for spot checks)."""
        rng = np.random.default_rng(seed)
        out = list(ids)
        for _ in range(max_new):
            lg = self.logits([out])[0, -1].float().cpu().numpy()
            if temperature <= 0:
                nxt = int(lg.argmax())
            else:
                p = np.exp((lg - lg.max()) / temperature)
                nxt = int(rng.choice(len(p), p=p / p.sum()))
            out.append(nxt)
            if stop and nxt in stop:
                break
        return out

    # ---- persistence -----------------------------------------------------------
    def checkpoint(self, extra: dict | None = None) -> None:
        self.cache.flush()
        updates = {"step": self.step, "opt": self.opt.to_dict(), "updated": time.time(), **(extra or {})}
        if self.mode == "lora":
            self.store.save("adapters", {k: v.cpu() for k, v in self.adapters.items()})
            if self.adapter_state:
                st = {k: v.cpu() for k, v in self.adapter_state.items()}
                st["__t"] = torch.tensor(self.adapter_t, dtype=torch.int32)
                self.store.save("adapters.opt", st)
            updates["lora"] = self.lora.to_dict()
        self.store.commit(updates)
        self._dirty = False

    def close(self) -> None:
        if self._dirty or self.store.pending:
            self.checkpoint()
        self.cache.entries.clear()
        self.cache.total = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
