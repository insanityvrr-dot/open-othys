"""Correctness tests: the streaming engine must match ordinary in-memory MLX training."""

import pytest

pytest.importorskip("mlx.core")  # MLX backend (Apple silicon, or Linux CPU builds)

import hashlib
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from sundance import Config, LoRAConfig, OptConfig, Trainer, create
from sundance.data import MarkovData
from sundance.lora import wrap_lora
from sundance.store import ShardStore

from _ref import load_monolith, loss_fn

TOL = 2e-5
ADAM = dict(lr=1e-3, weight_decay=0.01, decay_min_ndim=0)


def params_of(root):
    return dict(tree_flatten(load_monolith(root).parameters()))


def max_diff(a, b):
    assert a.keys() == b.keys()
    return max(float(mx.abs(a[k] - b[k]).max()) for k in a)


def run_reference(root, data, steps, optimizer, start=0):
    ref = load_monolith(root)
    vg = nn.value_and_grad(ref, loss_fn)
    losses = []
    for s in range(start, start + steps):
        x, y = data.get(s)
        loss, g = vg(ref, mx.array(x), mx.array(y))
        optimizer.update(ref, g)
        mx.eval(ref.parameters(), optimizer.state)
        losses.append(float(loss))
    return losses, dict(tree_flatten(ref.parameters()))


def run_sundance(root, data, steps, start=0, **kw):
    kw.setdefault("opt", OptConfig(**ADAM))
    with Trainer(root, **kw) as tr:
        assert tr.step == start
        return [tr.train_step(*data.get(s)) for s in range(start, start + steps)]


@pytest.fixture
def dense(tmp_path):
    root = tmp_path / "m"
    create(root, Config(vocab_size=64, d_model=64, n_layers=3, n_heads=4))
    return root, MarkovData(64, 16, 4)


def test_dense_adamw_matches_in_memory_training(dense):
    root, data = dense
    ref_losses, ref_params = run_reference(
        root, data, 8, optim.AdamW(learning_rate=1e-3, weight_decay=0.01, bias_correction=True))
    losses = run_sundance(root, data, 8)
    assert np.allclose(losses, ref_losses, atol=TOL)
    assert max_diff(params_of(root), ref_params) < TOL


def test_sgd_matches_in_memory_training(dense):
    root, data = dense
    ref_losses, ref_params = run_reference(root, data, 6, optim.SGD(learning_rate=0.05))
    losses = run_sundance(root, data, 6, opt=OptConfig(kind="sgd", lr=0.05, weight_decay=0))
    assert np.allclose(losses, ref_losses, atol=TOL)
    assert max_diff(params_of(root), ref_params) < TOL


@pytest.mark.parametrize("kw", [
    dict(cache_gb=4.0, checkpoint_every=3),      # everything cached, write-back every 3 steps
    dict(cache_gb=0.0005, checkpoint_every=2),   # ~0.5 MB: partial caching, evictions mid-transaction
    dict(activations="disk"),
    dict(inplace=True),
    dict(prefetch=False, free_after_use=False),
])
def test_engine_options_do_not_change_the_result(dense, kw):
    root, data = dense
    ref_losses, ref_params = run_reference(
        root, data, 6, optim.AdamW(learning_rate=1e-3, weight_decay=0.01, bias_correction=True))
    losses = run_sundance(root, data, 6, **kw)
    assert np.allclose(losses, ref_losses, atol=TOL)
    assert max_diff(params_of(root), ref_params) < TOL


def test_moe_sgd_matches_dense_reference(tmp_path):
    root = tmp_path / "m"
    create(root, Config(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=96, n_experts=8, top_k=2))
    data = MarkovData(64, 12, 3)
    ref_losses, ref_params = run_reference(root, data, 6, optim.SGD(learning_rate=0.05))
    losses = run_sundance(root, data, 6, opt=OptConfig(kind="sgd", lr=0.05, weight_decay=0))
    assert np.allclose(losses, ref_losses, atol=TOL)
    assert max_diff(params_of(root), ref_params) < TOL


def test_moe_adamw_matches_when_all_experts_are_used(tmp_path):
    root = tmp_path / "m"
    create(root, Config(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=96, n_experts=2, top_k=2))
    data = MarkovData(64, 12, 3)
    ref_losses, ref_params = run_reference(
        root, data, 6, optim.AdamW(learning_rate=1e-3, weight_decay=0.01, bias_correction=True))
    losses = run_sundance(root, data, 6)
    assert np.allclose(losses, ref_losses, atol=TOL)
    assert max_diff(params_of(root), ref_params) < TOL


def test_moe_only_touches_routed_experts(tmp_path):
    root = tmp_path / "m"
    create(root, Config(vocab_size=64, d_model=64, n_layers=1, n_heads=4, d_ff=96, n_experts=32, top_k=1))
    data = MarkovData(64, 4, 1)          # 4 tokens -> at most 4 experts routed
    shards = Path(root) / "shards"
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in shards.glob("*expert_*")}
    with Trainer(root, opt=OptConfig(kind="sgd", lr=0.1, weight_decay=0)) as tr:
        tr.train_step(*data.get(0))
        used = tr.experts_used
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in shards.glob("*expert_*")}
    changed = [n for n in before if before[n] != after[n]]
    assert 1 <= len(changed) <= 4
    assert used * 2 >= len(changed)        # forward + backward both count routed experts


def test_resume_is_exact(dense):
    root, data = dense
    ref_losses, ref_params = run_reference(
        root, data, 8, optim.AdamW(learning_rate=1e-3, weight_decay=0.01, bias_correction=True))
    a = run_sundance(root, data, 3)
    b = run_sundance(root, data, 5, start=3)
    assert np.allclose(a + b, ref_losses, atol=TOL)
    assert max_diff(params_of(root), ref_params) < TOL


CRASH = textwrap.dedent("""
    import os, sys
    sys.path.insert(0, {src!r})
    from sundance import Trainer, OptConfig
    from sundance.data import MarkovData
    import sundance.engine as E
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
            os._exit(9)            # die mid-step, after some shards were already rewritten
    tr.apply = dying
    tr.train_step(*data.get(3))
""")


def test_crash_mid_step_rolls_back_and_training_continues_exactly(dense):
    root, data = dense
    ref_losses, ref_params = run_reference(
        root, data, 6, optim.AdamW(learning_rate=1e-3, weight_decay=0.01, bias_correction=True))
    src = str(Path(__file__).resolve().parents[1])
    r = subprocess.run([sys.executable, "-c", CRASH.format(src=src, root=str(root))])
    assert r.returncode == 9
    assert list((Path(root) / "shards").glob("*.next.safetensors")), "crash should leave staged shards"
    store = ShardStore(root)
    assert store.recovered == "rolled_back"
    assert store.manifest["step"] == 3
    assert not list((Path(root) / "shards").glob("*.next.safetensors"))
    losses = run_sundance(root, data, 3, start=3)
    assert np.allclose(losses, ref_losses[3:], atol=TOL)
    assert max_diff(params_of(root), ref_params) < TOL


def test_crash_during_commit_rolls_forward(dense):
    root, data = dense
    ref_losses, ref_params = run_reference(
        root, data, 2, optim.AdamW(learning_rate=1e-3, weight_decay=0.01, bias_correction=True))
    tr = Trainer(root, opt=OptConfig(**ADAM), checkpoint_every=100)
    tr.train_step(*data.get(0))
    tr.train_step(*data.get(1))
    tr.cache.flush()
    store = tr.store
    names = sorted(store.pending)
    # Reproduce a commit that died after the journal and half of the renames.
    from sundance.store import _atomic_json, JOURNAL
    _atomic_json(Path(root) / JOURNAL,
                 {"manifest": {**store.manifest, "step": 2, "opt": tr.opt.to_dict()}, "names": names})
    for n in names[: len(names) // 2]:
        os.replace(store._next(n), store._final(n))
    del tr
    store2 = ShardStore(root)
    assert store2.recovered == "rolled_forward"
    assert store2.manifest["step"] == 2
    assert max_diff(params_of(root), ref_params) < TOL


def test_lora_matches_in_memory_lora_and_never_writes_base_weights(dense):
    root, data = dense
    shards = Path(root) / "shards"
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in shards.glob("*.safetensors")}
    lcfg = LoRAConfig(rank=4, scale=2.0)
    tr = Trainer(root, mode="lora", lora=lcfg, opt=OptConfig(**ADAM))
    tr.eval_loss(*data.get(0))                   # initialises adapters
    init = {k: mx.array(v) for k, v in tr.adapters.items()}

    ref = load_monolith(root)
    ref.freeze()
    paths = [f"layers.{i}.attn.{p}" for i in range(3) for p in ("q", "v")]
    wrap_lora(ref, paths, 4, 2.0)
    ref.update(tree_unflatten(
        [(f"layers.{int(k.split('/')[0][-4:])}.{k.split('/')[1]}", v) for k, v in init.items()]))
    o = optim.AdamW(learning_rate=1e-3, weight_decay=0.01, bias_correction=True)
    vg = nn.value_and_grad(ref, loss_fn)
    ref_losses = []
    for s in range(6):
        x, y = data.get(s)
        loss, g = vg(ref, mx.array(x), mx.array(y))
        o.update(ref, g)
        mx.eval(ref.parameters(), o.state)
        ref_losses.append(float(loss))

    losses = [tr.train_step(*data.get(s)) for s in range(6)]
    written = tr.store.stats.bytes_written
    tr.close()
    assert np.allclose(losses, ref_losses, atol=TOL)
    trained = dict(tree_flatten(ref.trainable_parameters()))
    assert len(trained) == 12
    for k, v in trained.items():
        parts = k.split(".")
        ak = f"block_{int(parts[1]):04d}/{'.'.join(parts[2:])}"
        assert float(mx.abs(tr.adapters[ak] - v).max()) < TOL
    assert float(mx.abs(tr.adapters["block_0002/attn.q.lora_b"]).max()) > 0   # it actually learned
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in shards.glob("*.safetensors") if not p.name.startswith("adapters")}
    assert after == before
    assert written < 2_000_000

    # adapters and their optimizer state survive a restart
    with Trainer(root, mode="lora", opt=OptConfig(**ADAM)) as tr2:
        assert tr2.step == 6 and tr2.adapter_t == 6
        assert float(mx.abs(tr2.adapters["block_0002/attn.q.lora_b"]
                            - tr.adapters["block_0002/attn.q.lora_b"]).max()) == 0


def test_memory_stays_far_below_model_size(tmp_path):
    root = tmp_path / "big"
    cfg = Config(vocab_size=256, d_model=640, n_layers=24, n_heads=10)
    create(root, cfg)
    data = MarkovData(256, 8, 1)
    with Trainer(root, opt=OptConfig(**ADAM)) as tr:
        tr.train_step(*data.get(0))           # creates optimizer state on disk
        mx.clear_cache()
        mx.reset_peak_memory()
        tr.train_step(*data.get(1))
        peak = mx.get_peak_memory()
        on_disk = tr.store.total_bytes()      # weights + Adam moments
    weights = cfg.n_params() * 4
    assert on_disk > 2.9 * weights
    block = 12 * cfg.d_model ** 2 * 4
    print(f"weights {weights/1e6:.0f} MB, training state on disk {on_disk/1e6:.0f} MB, "
          f"peak memory {peak/1e6:.0f} MB, one block {block/1e6:.0f} MB")
    assert peak < 0.2 * weights, f"peak {peak/1e6:.0f} MB vs weights {weights/1e6:.0f} MB"
    assert peak < 0.07 * on_disk
    assert peak < 4.5 * block                 # memory scales with one block, not with depth


def test_loss_goes_down(tmp_path):
    root = tmp_path / "m"
    create(root, Config(vocab_size=32, d_model=64, n_layers=2, n_heads=4))
    data = MarkovData(32, 32, 16)
    with Trainer(root, opt=OptConfig(lr=3e-3), cache_gb=1, checkpoint_every=50) as tr:
        losses = [tr.train_step(*data.get(s)) for s in range(150)]
        held_out = tr.eval_loss(*data.get(10_000))
    assert losses[0] > 3.2                       # ~ln(32) at initialisation
    assert np.mean(losses[-10:]) < 1.6
    assert held_out < 1.6                        # generalises to unseen batches; floor is ~0.94


# ---------------------------------------------------------------- v0.2: multi-batch steps

def run_reference_big_batch(root, data, steps, optimizer, micro, clip=None):
    """In-memory training where each step uses all micro-batches as one big batch."""
    ref = load_monolith(root)
    vg = nn.value_and_grad(ref, loss_fn)
    losses = []
    for s in range(steps):
        parts = [data.get(s, j) for j in range(micro)]
        x = mx.array(np.concatenate([p[0] for p in parts]))
        y = mx.array(np.concatenate([p[1] for p in parts]))
        loss, g = vg(ref, x, y)
        if clip:
            g, _ = optim.clip_grad_norm(g, clip)
        optimizer.update(ref, g)
        mx.eval(ref.parameters(), optimizer.state)
        losses.append(float(loss))
    return losses, dict(tree_flatten(ref.parameters()))


@pytest.mark.parametrize("kw", [dict(), dict(activations="disk"), dict(cache_gb=4.0, checkpoint_every=2)])
def test_micro_batches_equal_one_large_batch(dense, kw):
    root, data = dense
    ref_losses, ref_params = run_reference_big_batch(
        root, data, 5, optim.AdamW(learning_rate=1e-3, weight_decay=0.01, bias_correction=True), micro=3)
    with Trainer(root, opt=OptConfig(**ADAM), **kw) as tr:
        losses = [tr.train_step([data.get(s, j) for j in range(3)]) for s in range(5)]
        assert tr.last["micro_batches"] == 3
    assert np.allclose(losses, ref_losses, atol=TOL)
    assert max_diff(params_of(root), ref_params) < TOL


def test_micro_batches_read_and_write_the_model_once_per_step(dense):
    root, data = dense
    with Trainer(root, opt=OptConfig(**ADAM)) as tr:
        tr.train_step(*data.get(0))
        tr.train_step(*data.get(1))
        one = dict(tr.last)
        tr.train_step([data.get(2, j) for j in range(4)])
        four = dict(tr.last)
    assert four["read_bytes"] == one["read_bytes"]
    assert four["written_bytes"] == one["written_bytes"]
    assert four["tokens"] == 4 * one["tokens"]


def test_moe_micro_batches_equal_one_large_batch(tmp_path):
    root = tmp_path / "m"
    create(root, Config(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=96, n_experts=8, top_k=2))
    data = MarkovData(64, 12, 2)
    ref_losses, ref_params = run_reference_big_batch(root, data, 4, optim.SGD(learning_rate=0.05), micro=3)
    with Trainer(root, opt=OptConfig(kind="sgd", lr=0.05, weight_decay=0)) as tr:
        losses = [tr.train_step([data.get(s, j) for j in range(3)]) for s in range(4)]
    assert np.allclose(losses, ref_losses, atol=TOL)
    assert max_diff(params_of(root), ref_params) < TOL


@pytest.mark.parametrize("micro", [1, 3])
def test_global_clipping_matches_in_memory_global_clipping(dense, micro):
    root, data = dense
    clip = 0.3                                    # well below the natural gradient norm, so it bites
    ref_losses, ref_params = run_reference_big_batch(
        root, data, 5, optim.AdamW(learning_rate=1e-3, weight_decay=0.01, bias_correction=True),
        micro=micro, clip=clip)
    unclipped_losses, unclipped = run_reference_big_batch(
        root, data, 5, optim.SGD(learning_rate=0.5), micro=micro)
    clipped_sgd_losses, clipped_sgd = run_reference_big_batch(
        root, data, 5, optim.SGD(learning_rate=0.5), micro=micro, clip=clip)
    assert max_diff(unclipped, clipped_sgd) > 1e-3   # sanity: the clip threshold really is active
    root2 = root.parent / "m2"
    import shutil
    shutil.copytree(root, root2)
    with Trainer(root, opt=OptConfig(clip=clip, clip_mode="global", **ADAM)) as tr:
        losses = [tr.train_step([data.get(s, j) for j in range(micro)]) for s in range(5)]
    assert np.allclose(losses, ref_losses, atol=TOL)
    assert max_diff(params_of(root), ref_params) < TOL
    with Trainer(root2, opt=OptConfig(kind="sgd", lr=0.5, weight_decay=0, clip=clip, clip_mode="global")) as tr:
        losses = [tr.train_step([data.get(s, j) for j in range(micro)]) for s in range(5)]
    assert np.allclose(losses, clipped_sgd_losses, atol=TOL)
    assert max_diff(params_of(root2), clipped_sgd) < TOL


def test_expert_that_sat_out_gets_missed_weight_decay(tmp_path):
    root = tmp_path / "m"
    create(root, Config(vocab_size=64, d_model=64, n_layers=1, n_heads=4, d_ff=96, n_experts=32, top_k=1))
    data = MarkovData(64, 4, 1)
    lr, wd = 1e-2, 0.1
    store = ShardStore(root)
    names = [n for n in store.names() if "expert_" in n]
    before = {n: store.load(n) for n in names}
    first_seen = {}
    with Trainer(root, opt=OptConfig(lr=lr, weight_decay=wd)) as tr:
        for s in range(6):
            tr.train_step(*data.get(s))
            for n in names:
                if n not in first_seen and tr.store.exists(n + ".opt"):
                    first_seen[n] = s + 1
    late = [n for n, t in first_seen.items() if t >= 3]
    assert late, "need at least one expert first routed to at step 3 or later"
    n = late[0]
    t = first_seen[n]
    # Reproduce by hand: decay for the t-1 missed steps, then one AdamW step with the same gradient.
    # With a single update, m/v give update = lr * sign-like g/(|g|+eps); recover it from the stored moments.
    st = ShardStore(root)
    opt_state = st.load(n + ".opt")
    if int(opt_state["__t"].item()) != 1:
        pytest.skip("expert was routed to more than once; hand check needs a single update")
    after = st.load(n)
    for k, p0 in before[n].items():
        m, v = opt_state["m:" + k], opt_state["v:" + k]
        g = m / (1 - 0.9)
        expect = p0 * (1 - lr * wd) ** (t - 1) * (1 - lr * wd) - lr * g / (mx.abs(g) + 1e-8)
        assert float(mx.abs(after[k] - expect).max()) < 1e-5
        plain = p0 * (1 - lr * wd) - lr * g / (mx.abs(g) + 1e-8)
        assert float(mx.abs(after[k] - plain).max()) > 1e-5      # differs from an update with no catch-up


def test_native_cached_generation_matches_full_recompute(tmp_path):
    for cfg in (Config(vocab_size=64, d_model=64, n_layers=3, n_heads=4),
                Config(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=96, n_experts=4, top_k=2)):
        root = tmp_path / f"m{cfg.n_experts}"
        create(root, cfg)
        ref = load_monolith(root)
        prompt = [3, 9, 27, 1]
        with Trainer(root) as tr:
            out, lgs = tr.generate(prompt, 10, return_logits=True)
        seq = list(prompt)
        for i in range(10):
            r = ref(mx.array([seq]))[0, -1]
            assert float(mx.abs(r - lgs[i]).max()) < 1e-4
            seq.append(int(mx.argmax(r).item()))
        assert out == seq
