"""PyTorch backend: must equal ordinary in-memory PyTorch training, and must read
and write the same model files as the MLX backend."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from sundance.config import Config  # noqa: E402
from sundance.data import MarkovData  # noqa: E402
from sundance.lora import LoRAConfig  # noqa: E402
from sundance.optim import OptConfig  # noqa: E402
from sundance.pt import Trainer, create  # noqa: E402
from sundance.pt.verify import (ADAM, SGD, adamw, ce, load_monolith, max_diff, reference, run_all,  # noqa: E402
                                sgd, weights)
from sundance.pt.store import TorchShardStore  # noqa: E402

TOL = 5e-5


def params(root):
    return {n: p.detach() for n, p in load_monolith(root).named_parameters()}


@pytest.fixture
def dense(tmp_path):
    root = tmp_path / "m"
    create(root, Config(vocab_size=64, d_model=64, n_layers=3, n_heads=4))
    ref = tmp_path / "ref"
    shutil.copytree(root, ref)
    return root, ref, MarkovData(64, 16, 4)


@pytest.mark.parametrize("kw", [dict(), dict(cache_gb=4.0, checkpoint_every=3), dict(cache_gb=0.0005),
                                dict(activations="cpu")])
def test_adamw_matches_torch_optim(dense, kw):
    root, ref, data = dense
    ref_losses, ref_w = reference(ref, data, 6, adamw)
    with Trainer(root, opt=ADAM, device="cpu", **kw) as tr:
        losses = [tr.train_step(*data.get(s)) for s in range(6)]
    assert np.allclose(losses, ref_losses, atol=TOL)
    assert max_diff(params(root), ref_w) < TOL


def test_sgd_and_micro_batches(dense):
    root, ref, data = dense
    ref_losses, ref_w = reference(ref, data, 5, sgd, micro=3)
    with Trainer(root, opt=SGD, device="cpu") as tr:
        losses = [tr.train_step([data.get(s, j) for j in range(3)]) for s in range(5)]
    assert np.allclose(losses, ref_losses, atol=TOL)
    assert max_diff(params(root), ref_w) < TOL


def test_global_clipping_matches_clip_grad_norm(dense):
    root, ref, data = dense
    ref_losses, ref_w = reference(ref, data, 5, adamw, clip=0.3)
    opt = OptConfig(lr=1e-3, weight_decay=0.01, decay_min_ndim=0, clip=0.3, clip_mode="global")
    with Trainer(root, opt=opt, device="cpu") as tr:
        losses = [tr.train_step(*data.get(s)) for s in range(5)]
    assert np.allclose(losses, ref_losses, atol=TOL)
    assert max_diff(params(root), ref_w) < TOL


def test_moe_matches_dense_reference(tmp_path):
    root = tmp_path / "m"
    create(root, Config(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=96, n_experts=8, top_k=2))
    ref = tmp_path / "ref"
    shutil.copytree(root, ref)
    data = MarkovData(64, 12, 3)
    ref_losses, ref_w = reference(ref, data, 5, sgd)
    with Trainer(root, opt=SGD, device="cpu") as tr:
        losses = [tr.train_step(*data.get(s)) for s in range(5)]
        assert tr.experts_used < tr.experts_total
    assert np.allclose(losses, ref_losses, atol=TOL)
    assert max_diff(params(root), ref_w) < TOL


def test_lora_matches_in_memory_and_never_writes_base(dense):
    import torch.nn as nn
    from sundance.pt.engine import LoRALinear
    root, ref, data = dense
    before = {p.name: p.read_bytes() for p in (root / "shards").glob("*.safetensors")}
    tr = Trainer(root, mode="lora", lora=LoRAConfig(rank=4, scale=2.0), opt=ADAM, device="cpu")
    tr.eval_loss(*data.get(0))
    init = {k: v.clone() for k, v in tr.adapters.items()}
    m = load_monolith(ref)
    for p in m.parameters():
        p.requires_grad_(False)
    lora_params = []
    for i, layer in enumerate(m.layers):
        for path in ("q", "v"):
            lin = getattr(layer.attn, path)
            w = LoRALinear(lin, 4, 2.0)
            w.lora_a.data = init[f"block_{i:04d}/attn.{path}.lora_a"].clone()
            w.lora_b.data = init[f"block_{i:04d}/attn.{path}.lora_b"].clone()
            setattr(layer.attn, path, w)
            lora_params += [w.lora_a, w.lora_b]
    o = torch.optim.AdamW(lora_params, lr=1e-3, weight_decay=0.01, eps=1e-8)
    ref_losses = []
    for s in range(5):
        x, y = data.get(s)
        o.zero_grad()
        loss = ce(m, x, y)
        loss.backward()
        o.step()
        ref_losses.append(float(loss))
    losses = [tr.train_step(*data.get(s)) for s in range(5)]
    tr.close()
    assert np.allclose(losses, ref_losses, atol=TOL)
    assert float((tr.adapters["block_0002/attn.q.lora_a"] - m.layers[2].attn.q.lora_a).abs().max()) < TOL
    after = {p.name: p.read_bytes() for p in (root / "shards").glob("*.safetensors")
             if not p.name.startswith("adapters")}
    assert after == before


def test_resume_is_exact(dense):
    root, ref, data = dense
    _, ref_w = reference(ref, data, 6, adamw)
    for start in (0, 3):
        with Trainer(root, opt=ADAM, device="cpu") as tr:
            assert tr.step == start
            for s in range(start, start + 3):
                tr.train_step(*data.get(s))
    assert max_diff(params(root), ref_w) < TOL


def test_masked_targets_train_only_the_kept_positions(dense):
    root, ref, data = dense
    x, y = data.get(0)
    y = y.copy()
    y[:, :10] = -1                                       # e.g. a prompt in chat fine-tuning
    m = load_monolith(ref)
    lg = m(torch.as_tensor(x).long())
    keep = torch.as_tensor(y) >= 0
    expect = torch.nn.functional.cross_entropy(lg[keep], torch.as_tensor(y).long()[keep])
    with Trainer(root, opt=ADAM, device="cpu") as tr:
        assert abs(tr.eval_loss(x, y) - float(expect)) < 1e-5


def test_self_checks_pass():
    assert all(ok for _, ok, _ in run_all(log=lambda *a: None))


# ------------------------------------------------------------- same files on both backends

mlx_ok = True
try:
    import mlx.core  # noqa: F401
except ImportError:
    mlx_ok = False


@pytest.mark.skipif(not mlx_ok, reason="needs MLX too")
@pytest.mark.parametrize("experts", [0, 4])
def test_mlx_model_gives_same_logits_in_torch(tmp_path, experts):
    import mlx.core as mx
    from sundance import create as mlx_create
    from sundance.engine import Trainer as MlxTrainer
    root = tmp_path / "m"
    mlx_create(root, Config(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=96, n_experts=experts, top_k=2))
    x = np.random.default_rng(0).integers(0, 64, (2, 12))
    a = np.array(MlxTrainer(root).logits(x).astype(mx.float32))
    b = Trainer(root, device="cpu").logits(x).float().numpy()
    assert np.abs(a - b).max() < 1e-4


@pytest.mark.skipif(not mlx_ok, reason="needs MLX too")
def test_train_on_mlx_then_continue_on_torch(tmp_path):
    """Half the steps on a Mac, half on a PC: same result as all on one."""
    from sundance.engine import Trainer as MlxTrainer
    from sundance import create as mlx_create
    root = tmp_path / "m"
    mlx_create(root, Config(vocab_size=64, d_model=64, n_layers=3, n_heads=4))
    ref = tmp_path / "ref"
    shutil.copytree(root, ref)
    data = MarkovData(64, 16, 4)
    with Trainer(ref, opt=ADAM, device="cpu") as tr:
        for s in range(6):
            tr.train_step(*data.get(s))
    with MlxTrainer(root, opt=ADAM) as tr:
        for s in range(3):
            tr.train_step(*data.get(s))
    with Trainer(root, opt=ADAM, device="cpu") as tr:
        assert tr.step == 3
        for s in range(3, 6):
            tr.train_step(*data.get(s))
    assert max_diff(weights(root), weights(ref)) < 1e-4
