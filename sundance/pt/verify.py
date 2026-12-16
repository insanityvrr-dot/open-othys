"""Self-checks for the PyTorch backend: streamed training must equal ordinary
in-memory PyTorch training. Run with `sundance verify --backend torch`."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Config
from ..optim import OptConfig
from . import model as M
from .engine import Trainer, create
from .store import TorchShardStore

TOL = 5e-5


class DenseMoE(nn.Module):
    """MoEStage's maths computed the naive way: every expert on every token."""

    def __init__(self, cfg):
        super().__init__()
        self.core = M.MoECore(cfg)
        self.experts = nn.ModuleList([M.MLP(cfg.d_model, cfg.d_ff) for _ in range(cfg.n_experts)])
        self.k = cfg.top_k

    def forward(self, x):
        xn, logits = self.core(x)
        idx = torch.topk(logits, self.k, dim=-1).indices.detach()
        gates = torch.softmax(torch.gather(logits, -1, idx), dim=-1)
        out = 0
        for e, ex in enumerate(self.experts):
            w = (gates * (idx == e)).sum(-1, keepdim=True)
            out = out + w * ex(xn)
        return x + out


class Monolith(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.embed = M.Embed(cfg)
        layers = []
        for _ in range(cfg.n_layers):
            if cfg.n_experts:
                layers += [M.AttnBlock(cfg), DenseMoE(cfg)]
            else:
                layers.append(M.Block(cfg))
        self.layers = nn.ModuleList(layers)
        self.head = M.Head(cfg)

    def forward(self, x):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


def load_monolith(root) -> Monolith:
    store = TorchShardStore(root)
    cfg = Config.from_dict(store.manifest["config"])
    m = Monolith(cfg)
    sd = {f"embed.{k}": v for k, v in store.load("embed").items()}
    li = 0
    for i in range(cfg.n_layers):
        if cfg.n_experts:
            sd.update({f"layers.{li}.{k}": v for k, v in store.load(f"block_{i:04d}.attn").items()})
            li += 1
            sd.update({f"layers.{li}.core.{k}": v for k, v in store.load(f"block_{i:04d}.moe").items()})
            for e in range(cfg.n_experts):
                sd.update({f"layers.{li}.experts.{e}.{k}": v
                           for k, v in store.load(f"block_{i:04d}.moe.expert_{e:04d}").items()})
            li += 1
        else:
            sd.update({f"layers.{li}.{k}": v for k, v in store.load(f"block_{i:04d}").items()})
            li += 1
    sd.update({f"head.{k}": v for k, v in store.load("head").items()})
    m.load_state_dict(sd, strict=True)
    return m


def weights(root) -> dict:
    store = TorchShardStore(root)
    return {f"{n}/{k}": v for n in store.names() if not n.endswith(".opt") for k, v in store.load(n).items()}


def max_diff(a: dict, b: dict) -> float:
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)


def ce(model, x, y):
    lg = model(torch.as_tensor(np.asarray(x)).long())
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), torch.as_tensor(np.asarray(y)).long().reshape(-1))


def reference(root, data, steps, make_opt, micro=1, clip=None):
    """In-memory training; a step's micro-batches together form one big batch."""
    ref = load_monolith(root)
    opt = make_opt(ref.parameters())
    losses = []
    for s in range(steps):
        parts = [data.get(s, j) for j in range(micro)] if micro > 1 else [data.get(s)]
        x = np.concatenate([p[0] for p in parts])
        y = np.concatenate([p[1] for p in parts])
        opt.zero_grad()
        loss = ce(ref, x, y)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(ref.parameters(), clip)
        opt.step()
        losses.append(float(loss.detach()))
    return losses, {n: p.detach() for n, p in ref.named_parameters()}


def adamw(params):
    return torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01, eps=1e-8)


def sgd(params):
    return torch.optim.SGD(params, lr=0.05)


ADAM = OptConfig(lr=1e-3, weight_decay=0.01, decay_min_ndim=0)
SGD = OptConfig(kind="sgd", lr=0.05, weight_decay=0)

_CRASH = textwrap.dedent("""
    import os, sys
    sys.path.insert(0, {src!r})
    from sundance.optim import OptConfig
    from sundance.data import MarkovData
    from sundance.pt import Trainer
    data = MarkovData(64, 16, 4)
    tr = Trainer({root!r}, opt=OptConfig(lr=1e-3, weight_decay=0.01, decay_min_ndim=0), device="cpu")
    for s in range(3):
        tr.train_step(*data.get(s))
    calls = [0]
    orig = tr.apply
    def dying(*a, **k):
        orig(*a, **k)
        calls[0] += 1
        if calls[0] == 3:
            os._exit(9)
    tr.apply = dying
    tr.train_step(*data.get(3))
""")


def run_all(workdir=None, log=print, device: str = "cpu") -> list:
    """``device`` is where Sundance trains; the reference always runs on the CPU in float32."""
    from ..data import MarkovData
    tmp = Path(workdir or tempfile.mkdtemp(prefix="sundance-verify-pt-"))
    results = []

    def check(name, fn):
        root = tmp / name
        shutil.rmtree(root, ignore_errors=True)
        try:
            results.append((name, True, fn(root)))
        except Exception as e:  # noqa: BLE001
            results.append((name, False, f"{type(e).__name__}: {e}"))
        log(f"  [{'PASS' if results[-1][1] else 'FAIL'}] {name}: {results[-1][2]}")
        shutil.rmtree(root, ignore_errors=True)

    def compare(root, data, steps, make_opt, opt, micro=1, **kw):
        ref_root = root.parent / (root.name + "_ref")
        shutil.rmtree(ref_root, ignore_errors=True)
        shutil.copytree(root, ref_root)
        ref_losses, ref_w = reference(ref_root, data, steps, make_opt, micro)
        with Trainer(root, opt=opt, device=device, **kw) as tr:
            if micro > 1:
                losses = [tr.train_step([data.get(s, j) for j in range(micro)]) for s in range(steps)]
            else:
                losses = [tr.train_step(*data.get(s)) for s in range(steps)]
        got = {n: p.detach() for n, p in load_monolith(root).named_parameters()}
        shutil.rmtree(ref_root, ignore_errors=True)
        dl = float(np.max(np.abs(np.array(losses) - np.array(ref_losses))))
        dp = max_diff(got, ref_w)
        if dl > TOL or dp > TOL:
            raise AssertionError(f"mismatch: loss {dl:.2e}, weights {dp:.2e}")
        return f"max loss diff {dl:.1e}, max weight diff {dp:.1e} over {steps} steps"

    def dense(root):
        create(root, Config(vocab_size=64, d_model=64, n_layers=3, n_heads=4))
        return compare(root, MarkovData(64, 16, 4), 6, adamw, ADAM)

    def cached(root):
        create(root, Config(vocab_size=64, d_model=64, n_layers=3, n_heads=4))
        return compare(root, MarkovData(64, 16, 4), 6, adamw, ADAM, cache_gb=4.0, checkpoint_every=3)

    def moe(root):
        create(root, Config(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=96, n_experts=8, top_k=2))
        return compare(root, MarkovData(64, 12, 3), 5, sgd, SGD)

    def micro(root):
        create(root, Config(vocab_size=64, d_model=64, n_layers=3, n_heads=4))
        return compare(root, MarkovData(64, 16, 2), 5, adamw, ADAM, micro=3)

    def crash(root):
        create(root, Config(vocab_size=64, d_model=64, n_layers=3, n_heads=4))
        data = MarkovData(64, 16, 4)
        ref_root = root.parent / "crash_ref"
        shutil.rmtree(ref_root, ignore_errors=True)
        shutil.copytree(root, ref_root)
        _, ref_w = reference(ref_root, data, 6, adamw)
        src = str(Path(__file__).resolve().parents[2])
        r = subprocess.run([sys.executable, "-c", _CRASH.format(src=src, root=str(root))])
        if r.returncode != 9:
            raise AssertionError(f"crash helper exited with {r.returncode}")
        store = TorchShardStore(root)
        if store.recovered != "rolled_back" or store.manifest["step"] != 3:
            raise AssertionError(f"recovery gave {store.recovered} at step {store.manifest['step']}")
        with Trainer(root, opt=ADAM, device=device) as tr:
            for s in range(3, 6):
                tr.train_step(*data.get(s))
        dp = max_diff({n: p.detach() for n, p in load_monolith(root).named_parameters()}, ref_w)
        shutil.rmtree(ref_root, ignore_errors=True)
        if dp > TOL:
            raise AssertionError(f"post-crash run diverged ({dp:.2e})")
        return f"killed mid-step, rolled back to step 3, finished identical (weight diff {dp:.1e})"

    for name, fn in [("streaming_equals_in_memory_adamw", dense), ("write_back_cache_equals_in_memory", cached),
                     ("expert_paging_equals_dense_moe", moe), ("micro_batches_equal_one_large_batch", micro),
                     ("crash_mid_step_recovers_exactly", crash)]:
        check(name, fn)
    if workdir is None:
        shutil.rmtree(tmp, ignore_errors=True)
    return results
