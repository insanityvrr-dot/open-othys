"""The mlx-lm importer must reproduce mlx-lm's own results exactly."""

import pytest

pytest.importorskip("mlx.core")  # MLX backend (Apple silicon, or Linux CPU builds)

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

pytest.importorskip("mlx_lm")
from mlx_lm.models import llama
from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters
from mlx_lm.utils import load_model

from sundance import LoRAConfig, OptConfig, Trainer
from sundance.bridge import export_adapters, import_model, verify_import
from sundance.data import MarkovData

TOL = 3e-5
VOCAB = 96
CONFIG = dict(model_type="llama", hidden_size=64, num_hidden_layers=4, intermediate_size=128,
              num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=VOCAB,
              tie_word_embeddings=False)


FAMILY_EXTRA = dict(head_dim=16, query_pre_attn_scalar=16, max_position_embeddings=256, rope_theta=10000.0,
                    norm_epsilon=1e-5, layer_norm_eps=1e-5, embedding_multiplier=2.0, attention_multiplier=0.25,
                    residual_multiplier=0.5, logits_scaling=4.0, logit_scale=0.0625, sliding_window=4,
                    sliding_window_pattern=2, original_max_position_embeddings=256, use_bias=True,
                    attention_bias=False, mlp_bias=False)


def make_model(path: Path, tied=False, bits=None, family="llama"):
    import importlib
    cfg = dict(CONFIG, tie_word_embeddings=tied, model_type=family)
    if family != "llama":
        cfg.update(FAMILY_EXTRA)
    mod = importlib.import_module(f"mlx_lm.models.{family}")
    mx.random.seed(3)
    model = mod.Model(mod.ModelArgs.from_dict(cfg))
    if bits:
        nn.quantize(model, group_size=32, bits=bits)
        cfg["quantization"] = {"group_size": 32, "bits": bits}
    path.mkdir(parents=True)
    mx.save_safetensors(str(path / "model.safetensors"), dict(tree_flatten(model.parameters())))
    (path / "config.json").write_text(json.dumps(cfg))
    return cfg


def ce(model, x, y):
    return nn.losses.cross_entropy(model(x).astype(mx.float32), y, reduction="mean")


@pytest.mark.parametrize("tied,bits", [(False, None), (True, None), (False, 4), (True, 4), (False, 8)])
def test_streamed_logits_match_mlx_lm(tmp_path, tied, bits):
    make_model(tmp_path / "src", tied=tied, bits=bits)
    import_model(tmp_path / "src", tmp_path / "sd")
    assert verify_import(tmp_path / "sd", tmp_path / "src", tol=TOL) < TOL


FAMILIES = ["qwen2", "qwen3", "phi3", "olmo2", "starcoder2", "cohere", "granite", "gemma", "gemma2", "gemma3_text"]


@pytest.mark.parametrize("family", FAMILIES)
def test_each_model_family_matches_mlx_lm(tmp_path, family):
    make_model(tmp_path / "src", family=family)
    import_model(tmp_path / "src", tmp_path / "sd")
    assert verify_import(tmp_path / "sd", tmp_path / "src", tokens=12, tol=TOL) < TOL


@pytest.mark.parametrize("family", ["qwen3", "gemma2"])
def test_quantized_families_match_mlx_lm(tmp_path, family):
    make_model(tmp_path / "src", family=family, bits=4)
    import_model(tmp_path / "src", tmp_path / "sd")
    assert verify_import(tmp_path / "sd", tmp_path / "src", tokens=12, tol=TOL) < TOL


@pytest.mark.parametrize("family", ["llama", "gemma3_text", "gemma2"])
def test_cached_generation_matches_full_recompute(tmp_path, family):
    """Sliding-window families included: their caches must respect the window."""
    make_model(tmp_path / "src", family=family)
    import_model(tmp_path / "src", tmp_path / "sd")
    model, _ = load_model(tmp_path / "src")
    prompt = [5, 17, 3, 44, 9, 12]
    with Trainer(tmp_path / "sd") as tr:
        out, lgs = tr.generate(prompt, 8, return_logits=True)
    seq = list(prompt)
    for i in range(8):
        ref = model(mx.array([seq]))[0, -1].astype(mx.float32)
        assert float(mx.abs(ref - lgs[i]).max()) < 1e-4
        seq.append(int(mx.argmax(ref).item()))
    assert out == seq


def test_unverified_family_needs_force(tmp_path):
    cfg = make_model(tmp_path / "src")
    cfg["model_type"] = "internlm2"
    (tmp_path / "src" / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="not been verified"):
        import_model(tmp_path / "src", tmp_path / "sd")


@pytest.mark.parametrize("bits", [None, 4])
def test_lora_matches_mlx_lm_lora_and_exports(tmp_path, bits):
    make_model(tmp_path / "src", bits=bits)
    root = tmp_path / "sd"
    import_model(tmp_path / "src", root)
    shards = root / "shards"
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in shards.glob("*.safetensors")}
    data = MarkovData(VOCAB, 12, 4)
    opt = OptConfig(lr=2e-3, weight_decay=0.01, decay_min_ndim=0)
    tr = Trainer(root, mode="lora", lora=LoRAConfig(rank=4, scale=4.0, num_layers=3), opt=opt)
    assert tr.first_bw == 2                         # embed + block 0 are skipped in the backward pass
    tr.eval_loss(*data.get(0))
    init = {k: mx.array(v) for k, v in tr.adapters.items()}
    assert len(init) == 12

    # Reference: mlx-lm's own model and LoRA layers, trained in memory.
    ref, _ = load_model(tmp_path / "src")
    ref.freeze()
    linear_to_lora_layers(ref, 3, {"rank": 4, "scale": 4.0, "dropout": 0.0,
                                   "keys": ["self_attn.q_proj", "self_attn.v_proj"]})
    ref.update(tree_unflatten(
        [(f"model.layers.{int(k.split('/')[0][-4:])}.{k.split('/')[1]}", v) for k, v in init.items()]))
    assert len(tree_flatten(ref.trainable_parameters())) == 12
    o = optim.AdamW(learning_rate=2e-3, weight_decay=0.01, bias_correction=True)
    vg = nn.value_and_grad(ref, ce)
    ref_losses = []
    for s in range(6):
        x, y = data.get(s)
        loss, g = vg(ref, mx.array(x), mx.array(y))
        o.update(ref, g)
        mx.eval(ref.parameters(), o.state)
        ref_losses.append(float(loss))

    losses = [tr.train_step(*data.get(s)) for s in range(6)]
    tr.close()
    assert np.allclose(losses, ref_losses, atol=TOL)
    for k, v in tree_flatten(ref.trainable_parameters()):
        parts = k.split(".")
        ak = f"block_{int(parts[2]):04d}/{'.'.join(parts[3:])}"
        assert float(mx.abs(tr.adapters[ak] - v).max()) < TOL
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in shards.glob("*.safetensors") if not p.name.startswith("adapters")}
    assert after == before                           # base weights are never rewritten

    # Exported adapters load in mlx-lm and give the same logits as Sundance.
    out = export_adapters(root, tmp_path / "adapters")
    fresh, _ = load_model(tmp_path / "src")
    fresh = load_adapters(fresh, str(out))
    x = mx.array(data.get(99)[0])
    with Trainer(root, mode="lora") as tr2:
        got = tr2.logits(x).astype(mx.float32)
    assert float(mx.abs(fresh(x).astype(mx.float32) - got).max()) < TOL


def test_full_finetune_of_imported_model_matches_in_memory(tmp_path):
    make_model(tmp_path / "src")
    root = tmp_path / "sd"
    import_model(tmp_path / "src", root)
    data = MarkovData(VOCAB, 12, 4)
    ref, _ = load_model(tmp_path / "src")
    o = optim.AdamW(learning_rate=1e-3, weight_decay=0.01, bias_correction=True)
    vg = nn.value_and_grad(ref, ce)
    ref_losses = []
    for s in range(5):
        x, y = data.get(s)
        loss, g = vg(ref, mx.array(x), mx.array(y))
        o.update(ref, g)
        mx.eval(ref.parameters(), o.state)
        ref_losses.append(float(loss))
    with Trainer(root, opt=OptConfig(lr=1e-3, weight_decay=0.01, decay_min_ndim=0)) as tr:
        losses = [tr.train_step(*data.get(s)) for s in range(5)]
        x = mx.array(data.get(50)[0])
        got = tr.logits(x)
    assert np.allclose(losses, ref_losses, atol=TOL)
    assert float(mx.abs(ref(x) - got).max()) < 1e-3


# ------------------------------------------------------------------ Gemma 4

GEMMA4_TEXT = dict(model_type="gemma4_text", hidden_size=64, num_hidden_layers=6, intermediate_size=128,
                   num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1, head_dim=16,
                   global_head_dim=32, hidden_size_per_layer_input=0, num_kv_shared_layers=0,
                   attention_k_eq_v=True, sliding_window=4, sliding_window_pattern=3, use_double_wide_mlp=False,
                   enable_moe_block=False, final_logit_softcapping=30.0, tie_word_embeddings=True,
                   vocab_size=VOCAB, rms_norm_eps=1e-6)


def make_gemma4(path: Path, bits=None):
    """A tiny Gemma 4 in the same layout as mlx-community's 12B conversion,
    including the multimodal wrapper and stray vision/audio tensors."""
    from mlx_lm.models import gemma4
    cfg = {"model_type": "gemma4_unified", "vocab_size": VOCAB, "text_config": dict(GEMMA4_TEXT),
           "tie_word_embeddings": True}
    mx.random.seed(5)
    model = gemma4.Model(gemma4.ModelArgs.from_dict(cfg))
    if bits:
        nn.quantize(model, group_size=32, bits=bits)
        cfg["quantization"] = {"group_size": 32, "bits": bits}
    w = dict(tree_flatten(model.parameters()))
    w["embed_vision.embedding_projection.weight"] = mx.zeros((8, 64))
    w["embed_audio.embedding_projection.weight"] = mx.zeros((8, 64))
    path.mkdir(parents=True)
    mx.save_safetensors(str(path / "model.safetensors"), w)
    (path / "config.json").write_text(json.dumps(cfg))
    return model


@pytest.mark.parametrize("bits", [None, 4])
def test_gemma4_matches_mlx_lm(tmp_path, bits):
    make_gemma4(tmp_path / "src", bits=bits)
    import_model(tmp_path / "src", tmp_path / "sd")
    assert verify_import(tmp_path / "sd", tmp_path / "src", tokens=14, tol=TOL) < TOL


def test_gemma4_cached_generation_with_rotating_window(tmp_path):
    """Window 4, prompt 6, 10 new tokens: the sliding layers' caches wrap around."""
    make_gemma4(tmp_path / "src")
    import_model(tmp_path / "src", tmp_path / "sd")
    model, _ = load_model(tmp_path / "src")
    prompt = [5, 17, 3, 44, 9, 12]
    with Trainer(tmp_path / "sd") as tr:
        out, lgs = tr.generate(prompt, 10, return_logits=True)
    seq = list(prompt)
    for i in range(10):
        ref = model(mx.array([seq]))[0, -1].astype(mx.float32)
        assert float(mx.abs(ref - lgs[i]).max()) < 1e-4
        seq.append(int(mx.argmax(ref).item()))
    assert out == seq


def write_peft(path: Path, model, r=4, alpha=8.0, seed=11):
    """A PEFT adapter in the naming Unsloth/PEFT use for Gemma 4,
    with no v_proj on the global layers, which have none."""
    from sundance.lora import linear_dims
    rng = np.random.default_rng(seed)
    tensors = {}
    layers = model.language_model.model.layers
    for i, layer in enumerate(layers):
        named = dict(layer.named_modules())
        for p in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            if p not in named:
                continue
            ind, outd = linear_dims(named[p])
            pre = f"base_model.model.model.language_model.layers.{i}.{p}"
            tensors[pre + ".lora_A.weight"] = mx.array(rng.normal(0, 0.2, (r, ind)).astype(np.float32))
            tensors[pre + ".lora_B.weight"] = mx.array(rng.normal(0, 0.2, (outd, r)).astype(np.float32))
    path.mkdir(parents=True)
    mx.save_safetensors(str(path / "adapter_model.safetensors"), tensors, metadata={"format": "pt"})
    (path / "adapter_config.json").write_text(json.dumps(
        {"peft_type": "LORA", "r": r, "lora_alpha": alpha, "use_dora": False, "use_rslora": False,
         "rank_pattern": {}, "alpha_pattern": {}, "modules_to_save": None,
         "base_model_name_or_path": "tiny/gemma-4"}))
    return tensors


@pytest.mark.parametrize("bits", [None, 4])
def test_peft_adapter_matches_merged_reference(tmp_path, bits):
    from sundance.bridge import import_peft
    model = make_gemma4(tmp_path / "src", bits=bits)
    import_model(tmp_path / "src", tmp_path / "sd")
    tensors = write_peft(tmp_path / "adapter", model)
    info = import_peft(tmp_path / "adapter", tmp_path / "sd", log=lambda *a: None)
    assert info["layers"] == 6 and info["modules"] == 40       # 6 layers x 7, minus v_proj on 2 global layers
    # Reference: mlx-lm's own model with every adapted linear computing W x + (alpha/r) B A x.
    ref, _ = load_model(tmp_path / "src")
    from sundance.lora import wrap_lora
    for i, layer in enumerate(ref.language_model.model.layers):
        pre = f"base_model.model.model.language_model.layers.{i}."
        paths = sorted({k[len(pre):].rsplit(".lora_", 1)[0] for k in tensors if k.startswith(pre)})
        wrap_lora(layer, paths, 4, 2.0)
        updates = []
        for p in paths:
            updates.append((f"{p}.lora_a", tensors[pre + p + ".lora_A.weight"].T))
            updates.append((f"{p}.lora_b", tensors[pre + p + ".lora_B.weight"].T))
        layer.update(tree_unflatten(updates))
    x = mx.array([[3, 1, 4, 1, 5, 9, 2, 6, 5, 3]])
    with Trainer(tmp_path / "sd", mode="lora") as tr:
        got = tr.logits(x).astype(mx.float32)
        assert tr.lora.rank == 4 and tr.lora.scale == 2.0
    base, _ = load_model(tmp_path / "src")
    ref_lg = ref(x).astype(mx.float32)
    assert float(mx.abs(got - ref_lg).max()) < 1e-4
    assert float(mx.abs(base(x).astype(mx.float32) - ref_lg).max()) > 1e-2   # the adapter really changes outputs


def test_peft_rejects_mismatched_shapes(tmp_path):
    from sundance.bridge import import_peft
    model = make_gemma4(tmp_path / "src")
    import_model(tmp_path / "src", tmp_path / "sd")
    write_peft(tmp_path / "adapter", model)
    t = dict(mx.load(str(tmp_path / "adapter" / "adapter_model.safetensors")))
    t["base_model.model.model.language_model.layers.0.mlp.up_proj.lora_B.weight"] = mx.zeros((7, 4))
    mx.save_safetensors(str(tmp_path / "adapter" / "adapter_model.safetensors"), t)
    with pytest.raises(ValueError, match="do not fit"):
        import_peft(tmp_path / "adapter", tmp_path / "sd", log=lambda *a: None)


def test_chat_cache_reuse_across_turns_matches_fresh_prefill(tmp_path):
    """Follow-up turns feed only new tokens into the kept caches (including
    sliding-window caches that have wrapped); the result must equal processing
    the whole conversation from scratch."""
    from sundance.chat import Session
    make_gemma4(tmp_path / "src")
    import_model(tmp_path / "src", tmp_path / "sd")
    rng = np.random.default_rng(0)
    turn1 = [int(t) for t in rng.integers(1, VOCAB, 9)]
    with Trainer(tmp_path / "sd") as tr:
        s = Session(tr)
        s.prepare(turn1)
        for t in [7, 8, 9]:                       # the "answer", fed token by token
            s.feed([t])
        turn2 = s.ids + [int(t) for t in rng.integers(1, VOCAB, 6)]    # multi-token append past the window
        reused = s.prepare(turn2)
        assert len(s.ids) == len(turn2)
        fresh = Session(tr).prepare(turn2)
        assert float(mx.abs(reused - fresh).max()) < 1e-4
        edited = [turn2[0] + 1] + turn2[1:]       # history changed: must start over, not reuse
        a = s.prepare(edited)
        b = Session(tr).prepare(edited)
        assert float(mx.abs(a - b).max()) < 1e-4


def test_chat_end_to_end(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from sundance.chat import Chat
    make_gemma4(tmp_path / "src")
    words = ["<pad>", "<eot>", "<bos>"] + [f"w{i}" for i in range(VOCAB - 3)]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<pad>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / "src" / "tokenizer.json"))
    template = ("{% for m in messages %}{{ m['role'] }} {{ m['content'] }} <eot> {% endfor %}"
                "{% if add_generation_prompt %}model {% endif %}")
    (tmp_path / "src" / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<eot>", "pad_token": "<pad>",
         "chat_template": template}))
    import_model(tmp_path / "src", tmp_path / "sd")
    (tmp_path / "sd" / "source" / "system_prompt.txt").write_text("w5 w6")
    import io
    c = Chat(tmp_path / "sd", max_tokens=6, out=io.StringIO())
    assert c.system == "w5 w6" and 1 in c.stop
    r1 = c.ask("w10 w11 w12")
    r2 = c.ask("w13")
    assert r1["tokens"] <= 6 and r2["prompt_tokens"] > r1["prompt_tokens"]
    assert [m["role"] for m in c.messages] == ["user", "assistant", "user", "assistant"]
    c.command("/reset")
    assert c.messages == [] and c.session.ids == []


# ------------------------------------------------------------------ chat fine-tuning

def toy_chat_model(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    make_gemma4(tmp_path / "src")
    words = ["<pad>", "<eot>", "<bos>"] + [f"w{i}" for i in range(VOCAB - 3)]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<pad>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / "src" / "tokenizer.json"))
    template = ("{% for m in messages %}w3 {{ m['role'] }} {{ m['content'] }} <eot> {% endfor %}"
                "{% if add_generation_prompt %}w3 model {% endif %}")
    (tmp_path / "src" / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<eot>", "pad_token": "<pad>",
         "chat_template": template}))
    import_model(tmp_path / "src", tmp_path / "sd")
    rng = np.random.default_rng(1)
    with open(tmp_path / "train.jsonl", "w") as f:
        for _ in range(12):
            w = lambda n: " ".join(f"w{int(i)}" for i in rng.integers(10, VOCAB, n))
            f.write(json.dumps({"messages": [{"role": "system", "content": w(5)}, {"role": "user", "content": w(4)},
                                             {"role": "assistant", "content": w(int(rng.integers(2, 6)))}]}) + "\n")
    return tmp_path / "sd", tmp_path / "train.jsonl"


def test_chat_data_trains_only_on_the_reply(tmp_path):
    from sundance.data import ChatData
    root, path = toy_chat_model(tmp_path)
    d = ChatData(path, root / "source", log=None)
    first = json.loads(open(path).readline())
    x, y = d.example(0)
    ids, n_prompt = d.examples[0]
    reply = [int(t[1:]) + 3 for t in first["messages"][-1]["content"].split()]   # 3 special tokens come first
    assert ids[n_prompt:] == reply + [1]                 # reply tokens, then <eot>
    assert (y[0, : n_prompt - 1] == -1).all() and (y[0, n_prompt - 1:] >= 0).all()
    assert list(y[0, n_prompt - 1:]) == reply + [1]
    # every example is seen once per epoch, in a fresh order each epoch
    d2 = ChatData(path, root / "source", accumulate=3, log=None)
    seen = [tuple(d2.get(s, j)[0][0]) for s in range(4) for j in range(3)]
    assert len(set(seen)) == 12


def test_chat_finetune_matches_in_memory_reference(tmp_path):
    from sundance.data import ChatData
    from sundance.lora import wrap_lora
    root, path = toy_chat_model(tmp_path)
    d = ChatData(path, root / "source", accumulate=3, log=None)
    targets = ["self_attn.q_proj", "self_attn.v_proj", "mlp.down_proj"]
    opt = OptConfig(lr=2e-3, weight_decay=0.0, decay_min_ndim=0)
    tr = Trainer(root, mode="lora", lora=LoRAConfig(rank=4, scale=2.0, targets=targets), opt=opt)
    tr.eval_loss(*d.example(0))
    init = {k: mx.array(v) for k, v in tr.adapters.items()}

    ref, _ = load_model(tmp_path / "src")
    ref.freeze()
    for i, layer in enumerate(ref.language_model.model.layers):
        wrap_lora(layer, targets, 4, 2.0, optional=True)
    ref.update(tree_unflatten([(f"language_model.model.layers.{int(k.split('/')[0][-4:])}.{k.split('/')[1]}", v)
                               for k, v in init.items()]))

    def masked(model, xs, ys):
        total = 0.0
        for x, y in zip(xs, ys):
            keep = y >= 0
            per = nn.losses.cross_entropy(model(x).astype(mx.float32), mx.where(keep, y, 0), reduction="none")
            total = total + (per * keep).sum() / keep.sum()
        return total / len(xs)

    o = optim.AdamW(learning_rate=2e-3, weight_decay=0.0, bias_correction=True)
    vg = nn.value_and_grad(ref, masked)
    ref_losses = []
    for s in range(4):
        batch = [d.get(s, j) for j in range(3)]
        loss, g = vg(ref, [mx.array(b[0]) for b in batch], [mx.array(b[1]) for b in batch])
        o.update(ref, g)
        mx.eval(ref.parameters(), o.state)
        ref_losses.append(float(loss))
    losses = [tr.train_step([d.get(s, j) for j in range(3)]) for s in range(4)]
    tr.close()
    assert np.allclose(losses, ref_losses, atol=TOL)
    for k, v in tree_flatten(ref.trainable_parameters()):
        parts = k.split(".")
        ak = f"block_{int(parts[3]):04d}/{'.'.join(parts[4:])}"
        assert float(mx.abs(tr.adapters[ak] - v).max()) < TOL
    # global layers have no v_proj, so it is skipped there
    assert "block_0002/self_attn.v_proj.lora_a" not in tr.adapters
    assert "block_0001/self_attn.v_proj.lora_a" in tr.adapters


def test_train_command_time_budget_and_keep_best(tmp_path):
    import subprocess
    import sys
    root, path = toy_chat_model(tmp_path)
    src = str(Path(__file__).resolve().parents[1])
    cmd = [sys.executable, "-m", "sundance", "train", str(root), "--data", str(path), "--eval-data", str(path),
           "--mode", "lora", "--steps", "40", "--accumulate", "2", "--lr", "3e-3", "--eval-every", "4",
           "--keep-best", "--log-every", "4", "--lora-targets", "self_attn.q_proj,mlp.down_proj"]
    out = subprocess.run(cmd + ["--time-budget-hours", "0.0004"], capture_output=True, text=True,
                         env={**__import__("os").environ, "PYTHONPATH": src})
    assert out.returncode == 0, out.stderr[-2000:]
    assert "(time budget)" in out.stdout, out.stdout[-1500:]
    best = json.loads((root / "best.json").read_text())
    assert (root / "best-adapters" / "adapters.safetensors").exists()
    # resuming spends the remaining budget, then the exported adapters load in mlx-lm
    out2 = subprocess.run(cmd + ["--time-budget-hours", "0.0004"], capture_output=True, text=True,
                          env={**__import__("os").environ, "PYTHONPATH": src})
    assert "already used" in out2.stdout
    m, _ = load_model(tmp_path / "src")
    load_adapters(m, str(root / "best-adapters"))
    assert best["loss"] > 0
