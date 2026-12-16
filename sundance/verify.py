"""Self-checks: compare the streaming engine against ordinary in-memory MLX training.

``run_all`` trains small models both ways and requires matching losses and
weights, then checks exact resume and crash recovery. It is what
``sundance verify`` runs, and the test-suite uses the same reference model.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

from .model import AttnBlock, Block, Config, Embed, Head, MLP, MoECore
from .store import ShardStore


class DenseMoE(nn.Module):
    """Same maths as MoEStage, computed the naive way: every expert on every token."""

    def __init__(self, cfg):
        super().__init__()
        self.core = MoECore(cfg)
        self.experts = [MLP(cfg.d_model, cfg.d_ff) for _ in range(cfg.n_experts)]
        self.k = cfg.top_k

    def __call__(self, x):
        xn = self.core.norm(x)
        logits = self.core.router(xn)
        idx = mx.stop_gradient(mx.argpartition(-logits, kth=self.k - 1, axis=-1)[..., : self.k])
        gates = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
        out = 0
        for e, ex in enumerate(self.experts):
            w = (gates * (idx == e)).sum(axis=-1, keepdims=True)
            out = out + w * ex(xn)
        return x + out


class Monolith(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.embed = Embed(cfg)
        self.layers = []
        for _ in range(cfg.n_layers):
            if cfg.n_experts:
                self.layers.append(AttnBlock(cfg))
                self.layers.append(DenseMoE(cfg))
            else:
                self.layers.append(Block(cfg))
        self.head = Head(cfg)

    def __call__(self, tokens):
        h = self.embed(tokens)
        for l in self.layers:
            h = l(h)
        return self.head(h)


def load_monolith(root) -> Monolith:
    """Assemble the whole model in memory from a Sundance store."""
    store = ShardStore(root)
    cfg = Config.from_dict(store.manifest["config"])
    m = Monolith(cfg)
    items = []
    for k, v in store.load("embed").items():
        items.append((f"embed.{k}", v))
    li = 0
    for i in range(cfg.n_layers):
        if cfg.n_experts:
            for k, v in store.load(f"block_{i:04d}.attn").items():
                items.append((f"layers.{li}.{k}", v))
            li += 1
            for k, v in store.load(f"block_{i:04d}.moe").items():
                items.append((f"layers.{li}.core.{k}", v))
            for e in range(cfg.n_experts):
                for k, v in store.load(f"block_{i:04d}.moe.expert_{e:04d}").items():
                    items.append((f"layers.{li}.experts.{e}.{k}", v))
            li += 1
        else:
            for k, v in store.load(f"block_{i:04d}").items():
                items.append((f"layers.{li}.{k}", v))
            li += 1
    for k, v in store.load("head").items():
        items.append((f"head.{k}", v))
    m.load_weights(items, strict=True)
    mx.eval(m.parameters())
    return m


def loss_fn(model, x, y):
    return nn.losses.cross_entropy(model(x), y, reduction="mean")


TOL = 5e-5


def _flat(model):
    from mlx.utils import tree_flatten
    return dict(tree_flatten(model.parameters()))


def _max_diff(a: dict, b: dict) -> float:
    return max(float(mx.abs(a[k] - b[k]).max()) for k in a)


def _store_weights(root) -> dict:
    store = ShardStore(root)
    return {f"{n}/{k}": v for n in store.names() for k, v in store.load(n).items()}


def _dict_diff(a: dict, b: dict) -> float:
    if a.keys() != b.keys():
        return float("inf")
    return max(float(mx.abs(a[k].astype(mx.float32) - b[k].astype(mx.float32)).max()) for k in a)


def _reference(root, data, steps, optimizer):
    ref = load_monolith(root)
    vg = nn.value_and_grad(ref, loss_fn)
    losses = []
    for s in range(steps):
        x, y = data.get(s)
        loss, g = vg(ref, mx.array(x), mx.array(y))
        optimizer.update(ref, g)
        mx.eval(ref.parameters(), optimizer.state)
        losses.append(float(loss))
    return losses, _flat(ref)


_CRASH = textwrap.dedent("""
    import os, sys
    sys.path.insert(0, {src!r})
    from sundance import Trainer, OptConfig
    from sundance.data import MarkovData
    data = MarkovData(64, 16, 4)
    tr = Trainer({root!r}, opt=OptConfig(lr=1e-3, weight_decay=0.01, decay_min_ndim=0))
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


def run_all(workdir=None, log=print) -> list:
    """Run every self-check. Returns ``[(name, passed, detail), ...]``."""
    import mlx.optimizers as optim

    from .data import MarkovData
    from .engine import Trainer
    from .model import create
    from .optim import OptConfig

    tmp = Path(workdir or tempfile.mkdtemp(prefix="sundance-verify-"))
    tmp.mkdir(parents=True, exist_ok=True)
    results = []
    adam = dict(lr=1e-3, weight_decay=0.01, decay_min_ndim=0)

    def mlx_adamw():
        return optim.AdamW(learning_rate=1e-3, weight_decay=0.01, bias_correction=True)

    def check(name, fn):
        root = tmp / name
        shutil.rmtree(root, ignore_errors=True)
        try:
            detail = fn(root)
            results.append((name, True, detail))
        except Exception as e:                      # noqa: BLE001 - report every failure
            results.append((name, False, f"{type(e).__name__}: {e}"))
        log(f"  [{'PASS' if results[-1][1] else 'FAIL'}] {name}: {results[-1][2]}")
        shutil.rmtree(root, ignore_errors=True)

    def compare(root, data, steps, ref_opt, **kw):
        ref_losses, ref_params = _reference(root, data, steps, ref_opt)
        with Trainer(root, **kw) as tr:
            losses = [tr.train_step(*data.get(s)) for s in range(steps)]
        dl = float(np.max(np.abs(np.array(losses) - np.array(ref_losses))))
        dp = _max_diff(_flat(load_monolith(root)), ref_params)
        if dl > TOL or dp > TOL:
            raise AssertionError(f"mismatch: loss diff {dl:.2e}, weight diff {dp:.2e}")
        return f"max loss diff {dl:.1e}, max weight diff {dp:.1e} over {steps} steps"

    def dense(root):
        create(root, Config(vocab_size=64, d_model=64, n_layers=3, n_heads=4))
        return compare(root, MarkovData(64, 16, 4), 8, mlx_adamw(), opt=OptConfig(**adam))

    def cached(root):
        create(root, Config(vocab_size=64, d_model=64, n_layers=3, n_heads=4))
        return compare(root, MarkovData(64, 16, 4), 8, mlx_adamw(), opt=OptConfig(**adam),
                       cache_gb=4.0, checkpoint_every=3)

    def moe(root):
        create(root, Config(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=96,
                            n_experts=8, top_k=2))
        return compare(root, MarkovData(64, 12, 3), 6, optim.SGD(learning_rate=0.05),
                       opt=OptConfig(kind="sgd", lr=0.05, weight_decay=0))

    def resume(root):
        create(root, Config(vocab_size=64, d_model=64, n_layers=3, n_heads=4))
        data = MarkovData(64, 16, 4)
        ref_losses, ref_params = _reference(root, data, 6, mlx_adamw())
        losses = []
        for start in (0, 2, 4):
            with Trainer(root, opt=OptConfig(**adam)) as tr:
                losses += [tr.train_step(*data.get(s)) for s in range(start, start + 2)]
        dp = _max_diff(_flat(load_monolith(root)), ref_params)
        if dp > TOL or float(np.max(np.abs(np.array(losses) - np.array(ref_losses)))) > TOL:
            raise AssertionError(f"resumed run diverged (weight diff {dp:.2e})")
        return f"3 sessions equal one uninterrupted run (weight diff {dp:.1e})"

    def crash(root):
        create(root, Config(vocab_size=64, d_model=64, n_layers=3, n_heads=4))
        data = MarkovData(64, 16, 4)
        ref_losses, ref_params = _reference(root, data, 6, mlx_adamw())
        src = str(Path(__file__).resolve().parents[1])
        r = subprocess.run([sys.executable, "-c", _CRASH.format(src=src, root=str(root))])
        if r.returncode != 9:
            raise AssertionError(f"crash helper exited with {r.returncode}")
        store = ShardStore(root)
        if store.recovered != "rolled_back" or store.manifest["step"] != 3:
            raise AssertionError(f"recovery gave {store.recovered} at step {store.manifest['step']}")
        with Trainer(root, opt=OptConfig(**adam)) as tr:
            for s in range(3, 6):
                tr.train_step(*data.get(s))
        dp = _max_diff(_flat(load_monolith(root)), ref_params)
        if dp > TOL:
            raise AssertionError(f"post-crash run diverged (weight diff {dp:.2e})")
        return f"killed mid-step, rolled back to step 3, finished identical (weight diff {dp:.1e})"

    def micro(root):
        create(root, Config(vocab_size=64, d_model=64, n_layers=3, n_heads=4))
        data = MarkovData(64, 16, 2)
        ref = load_monolith(root)
        o = mlx_adamw()
        vg = nn.value_and_grad(ref, loss_fn)
        ref_losses = []
        for s in range(5):
            parts = [data.get(s, j) for j in range(3)]
            x = mx.array(np.concatenate([p[0] for p in parts]))
            y = mx.array(np.concatenate([p[1] for p in parts]))
            loss, g = vg(ref, x, y)
            o.update(ref, g)
            mx.eval(ref.parameters(), o.state)
            ref_losses.append(float(loss))
        with Trainer(root, opt=OptConfig(**adam)) as tr:
            losses = [tr.train_step([data.get(s, j) for j in range(3)]) for s in range(5)]
        dl = float(np.max(np.abs(np.array(losses) - np.array(ref_losses))))
        dp = _max_diff(_flat(load_monolith(root)), _flat(ref))
        if dl > TOL or dp > TOL:
            raise AssertionError(f"mismatch: loss diff {dl:.2e}, weight diff {dp:.2e}")
        return f"3 micro-batches per step equal one 3x batch (weight diff {dp:.1e})"

    for name, fn in [("streaming_equals_in_memory_adamw", dense), ("write_back_cache_equals_in_memory", cached),
                     ("expert_paging_equals_dense_moe", moe), ("micro_batches_equal_one_large_batch", micro),
                     ("resume_is_exact", resume), ("crash_mid_step_recovers_exactly", crash)]:
        check(name, fn)
    if workdir is None:
        shutil.rmtree(tmp, ignore_errors=True)
    return results
