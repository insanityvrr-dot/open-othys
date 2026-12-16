"""Import models in mlx-lm format and run them through the streaming engine.

``import_model`` splits an mlx-lm model directory into per-block shards without
ever loading the whole model, so a model larger than memory can be imported.
The block architecture itself comes from mlx-lm, so Sundance only orchestrates.

Verified against mlx-lm for the families in ``FAMILIES``: Llama (and Mistral),
Qwen 2 and 3, Phi-3, OLMo 2, StarCoder 2, Cohere, Granite, and Gemma 1, 2 and 3.
Other families with the same layout (``model.embed_tokens``, ``model.layers.N``,
``model.norm``, ``lm_head``) can be imported with ``force=True``; run
``verify_import`` on them before trusting the result.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from .stages import DenseStage, HeadStage
from .store import ShardStore

LORA_DEFAULT = ("self_attn.q_proj", "self_attn.v_proj")


def _softcap(cap):
    return lambda out: mx.tanh(out / cap) * cap


# What each family does outside its transformer blocks. Each entry is checked by
# tests/test_bridge.py against mlx-lm's own model before it is listed here.
FAMILIES = {
    "llama": {}, "qwen2": {}, "qwen3": {}, "phi3": {}, "olmo2": {}, "starcoder2": {},
    "cohere": {"logits": lambda a: (lambda out: out * a.logit_scale)},
    "granite": {"embed": lambda a: (lambda h: h * a.embedding_multiplier),
                "logits": lambda a: (lambda out: out / a.logits_scaling)},
    "gemma": {"embed": lambda a: (lambda h: h * (a.hidden_size ** 0.5))},
    "gemma2": {"embed": lambda a: (lambda h: h * (a.hidden_size ** 0.5)),
               "logits": lambda a: _softcap(a.final_logit_softcapping), "mask_array": True},
    "gemma3_text": {"embed": lambda a: (lambda h: h * mx.array(a.hidden_size ** 0.5, mx.bfloat16).astype(h.dtype)),
                    "block": lambda mod, a, i: mod.TransformerBlock(a, i),
                    "window": lambda a, i: a.sliding_window
                    if (i % a.sliding_window_pattern) != a.sliding_window_pattern - 1 else None},
}


def _gemma4_inner(mod, config):
    from mlx_lm.models import gemma4_text
    wargs = mod.ModelArgs.from_dict(config)
    text = dict(wargs.text_config)
    return gemma4_text, gemma4_text.ModelArgs.from_dict(text), text


def _gemma4_check(a):
    if a.hidden_size_per_layer_input or a.num_kv_shared_layers:
        raise ValueError("This Gemma 4 variant uses per-layer inputs or shares key/values between layers "
                         "(the small E2B/E4B models). Sundance supports the 12B/27B-style variants without them.")


def _gemma4_sanitize(mod, config, weights):
    # The family's own clean-up, run on lazily loaded tensors: drops the vision and
    # audio parts and anything mlx-lm does not use. Nothing is read from disk here.
    return mod.Model(mod.ModelArgs.from_dict(config)).sanitize(weights)


def _rotating(a, i):
    from mlx_lm.models.cache import KVCache, RotatingKVCache
    if a.layer_types[i] == "sliding_attention":
        return RotatingKVCache(max_size=a.sliding_window, keep=0)
    return KVCache()


FAMILIES["gemma4"] = {
    "inner": _gemma4_inner, "check": _gemma4_check, "sanitize": _gemma4_sanitize,
    "strip": "language_model.", "block": lambda mod, a, i: mod.DecoderLayer(a, i),
    "block_out": lambda r: r[0],
    "window": lambda a, i: a.sliding_window if a.layer_types[i] == "sliding_attention" else None,
    "cache": _rotating,
    "embed": lambda a: (lambda h: h * (a.hidden_size ** 0.5)),
    "logits": lambda a: _softcap(a.final_logit_softcapping),
}
FAMILIES["llama"] = {
    "block": lambda mod, a, i: mod.TransformerBlock(a, use_sliding=a.layer_types[i] == "sliding_attention"),
    "window": lambda a, i: a.sliding_window if a.layer_types[i] == "sliding_attention" else None,
}
VERIFIED = set(FAMILIES)

_SIDE_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
               "tokenizer.model", "chat_template.jinja", "generation_config.json", "added_tokens.json")


def _resolve_type(model_type: str) -> str:
    try:
        from mlx_lm.utils import MODEL_REMAPPING
        return MODEL_REMAPPING.get(model_type, model_type)
    except Exception:
        return model_type


def _module(model_type: str):
    try:
        return importlib.import_module(f"mlx_lm.models.{_resolve_type(model_type)}")
    except ImportError as e:
        raise ImportError("Importing models needs mlx-lm (pip install mlx-lm) and a model "
                          f"family it supports; could not load '{model_type}'") from e


def _resolve(config: dict):
    """-> (spec, top-level module, block module, block args, block config dict)"""
    family = _resolve_type(config["model_type"])
    spec = FAMILIES.get(family, {})
    mod = _module(config["model_type"])
    if "inner" in spec:
        inner, args, inner_cfg = spec["inner"](mod, config)
    else:
        inner, args, inner_cfg = mod, mod.ModelArgs.from_dict(config), config
    if "check" in spec:
        spec["check"](args)
    return spec, mod, inner, args, inner_cfg


def _layout_id(flat: dict) -> str:
    sig = sorted((k, tuple(v.shape), str(v.dtype)) for k, v in flat.items())
    return hashlib.sha1(repr(sig).encode()).hexdigest()[:12]


def import_model(src, dst, force: bool = False, progress=None) -> ShardStore:
    src, dst = Path(src), Path(dst)
    with open(src / "config.json") as f:
        config = json.load(f)
    model_type = config["model_type"]
    if _resolve_type(model_type) not in VERIFIED and not force:
        raise ValueError(f"Model family '{model_type}' has not been verified with Sundance. "
                         "Pass force=True (--force) to import it anyway, then run verify.")
    spec, mod, inner, args, _ = _resolve(config)
    files = sorted(p for p in src.glob("*.safetensors") if not p.name.startswith("adapters"))
    if not files:
        raise FileNotFoundError(f"No .safetensors weights in {src}")
    lazy = {}
    for f in files:                       # lazy: nothing is read until evaluated
        lazy.update(mx.load(str(f)))
    lazy = {k: v for k, v in lazy.items() if "rotary_emb.inv_freq" not in k}
    if "sanitize" in spec:
        lazy = spec["sanitize"](mod, config, lazy)
    strip = spec.get("strip", "")
    if strip:
        lazy = {k[len(strip):]: v for k, v in lazy.items() if k.startswith(strip)}

    n_layers = args.num_hidden_layers
    groups = {"embed": {}, "head": {}}
    for i in range(n_layers):
        groups[f"block_{i:04d}"] = {}
    unknown = []
    for k, v in lazy.items():
        if k.startswith("model.embed_tokens."):
            groups["embed"][k[len("model."):]] = v
        elif k.startswith("model.norm."):
            groups["head"]["norm." + k[len("model.norm."):]] = v
        elif k.startswith("lm_head."):
            groups["head"][k] = v
        elif k.startswith("model.layers."):
            rest = k[len("model.layers."):]
            idx, _, sub = rest.partition(".")
            groups[f"block_{int(idx):04d}"][sub] = v
        else:
            unknown.append(k)
    if unknown:
        raise ValueError(f"Unsupported weight layout; unrecognised tensors such as {unknown[:4]}")
    tied = not any(k.startswith("lm_head.") for k in groups["head"])
    if tied:
        for k, v in groups["embed"].items():
            groups["head"][k] = v

    store = ShardStore(dst, create=True)
    layouts = {}
    for n, (name, flat) in enumerate(groups.items()):
        if not flat:
            raise ValueError(f"No weights found for '{name}'")
        mx.eval(list(flat.values()))
        store.save_direct(name, flat)
        layouts[name] = _layout_id(flat)
        for v in flat.values():
            del v
        groups[name] = None
        mx.clear_cache()
        if progress:
            progress(n + 1, n_layers + 2)
    side = dst / "source"
    side.mkdir(exist_ok=True)
    for fn in _SIDE_FILES:
        if (src / fn).exists():
            shutil.copy2(src / fn, side / fn)
    store.manifest.update({"arch": "mlx_lm", "model_type": model_type, "config": config,
                           "tied": tied, "n_layers": n_layers, "layouts": layouts, "step": 0})
    store.write_manifest()
    return store


class _Embed(nn.Module):
    def __init__(self, args, post=None):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self._post = post

    def __call__(self, tokens):
        h = self.embed_tokens(tokens)
        return self._post(h) if self._post else h


class _Head(nn.Module):
    def __init__(self, args, tied: bool, norm: nn.Module, post=None):
        super().__init__()
        self.tied = tied
        self.norm = norm
        self._post = post
        if tied:
            self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        else:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, h):
        h = self.norm(h)
        out = self.embed_tokens.as_linear(h) if self.tied else self.lm_head(h)
        return self._post(out) if self._post else out


def _final_norm(mod, config):
    """The family's own final-norm module (class, epsilon, offsets), taken from a
    one-layer copy of its model so nothing large is ever allocated."""
    try:
        skel = mod.Model(mod.ModelArgs.from_dict({**config, "num_hidden_layers": 1, "layer_types": None}))
    except Exception:
        skel = mod.Model(mod.ModelArgs.from_dict(config))       # lazy: weights are never evaluated
    return skel.model.norm


def build_stages(manifest: dict) -> list:
    from mlx_lm.models.base import create_attention_mask

    config = manifest["config"]
    spec, _, mod, args, inner_cfg = _resolve(config)
    qp = spec.get("strip", "")
    quant = config.get("quantization")
    layouts = manifest.get("layouts", {})
    make_block = spec.get("block", lambda mod, a, i: mod.TransformerBlock(a))
    block_out = spec.get("block_out", lambda r: r)
    cache_of = spec.get("cache")
    window_of = spec.get("window", lambda a, i: None)
    as_array = spec.get("mask_array", False)
    embed_post = spec["embed"](args) if "embed" in spec else None
    logits_post = spec["logits"](args) if "logits" in spec else None

    def quantize(m, flat, prefix):
        if not quant or flat is None:
            return m

        def pred(p, sub):
            override = quant.get(prefix + p)
            if isinstance(override, dict):
                return override
            if not hasattr(sub, "to_quantized"):
                return False
            return f"{p}.scales" in flat

        nn.quantize(m, group_size=quant["group_size"], bits=quant["bits"],
                    mode=quant.get("mode", "affine"), class_predicate=pred)
        return m

    def block_calls(i):
        w = window_of(args, i)

        def call(m, h):
            return block_out(m(h, create_attention_mask(h, None, window_size=w, return_array=as_array), None))

        def decode(m, h, cache):
            return block_out(m(h, create_attention_mask(h, cache, window_size=w, return_array=as_array), cache))

        return call, decode

    def cache_maker(i):
        if cache_of is not None:
            return lambda: cache_of(args, i)

        def new_cache():
            from mlx_lm.models.cache import KVCache
            return KVCache()
        return new_cache

    stages = [DenseStage(
        "embed", lambda flat: quantize(_Embed(args, embed_post), flat, qp + "model."),
        ("embed", layouts.get("embed")), takes_tokens=True)]
    for i in range(manifest["n_layers"]):
        name = f"block_{i:04d}"
        call, decode = block_calls(i)
        # Blocks of different kinds (sliding / global) get different module skeletons.
        kind = ("block", layouts.get(name), window_of(args, i))
        stages.append(DenseStage(
            name, lambda flat, i=i: quantize(make_block(mod, args, i), flat, f"{qp}model.layers.{i}."),
            kind, call=call, adaptable=True, lora_default=LORA_DEFAULT,
            decode_call=decode, new_cache=cache_maker(i)))
    tied = manifest["tied"]
    stages.append(HeadStage("head", lambda flat: quantize(_Head(args, tied, _final_norm(mod, inner_cfg), logits_post),
                                                          flat, qp),
                            ("head", layouts.get("head"))))
    return stages


def export_adapters(root, out_dir) -> Path:
    """Write trained adapters in mlx-lm's adapter format."""
    store = ShardStore(root)
    man = store.manifest
    if man.get("arch") != "mlx_lm":
        raise ValueError("Adapters can only be exported for models imported from mlx-lm")
    if not store.exists("adapters"):
        raise FileNotFoundError("This model has no trained adapters")
    lora = man["lora"]
    # mlx-lm names layers from the top-level model, e.g. language_model.model.layers.N for Gemma 4
    prefix = FAMILIES.get(_resolve_type(man["config"]["model_type"]), {}).get("strip", "")
    out = {}
    blocks = set()
    paths = set()
    for k, v in store.load("adapters").items():
        shard, _, rest = k.partition("/")
        i = int(shard.split("_")[1])
        blocks.add(i)
        paths.add(rest.rsplit(".", 1)[0])
        out[f"{prefix}model.layers.{i}.{rest}"] = v
    n_layers = man["n_layers"]
    num = n_layers - min(blocks)
    if blocks != set(range(n_layers - num, n_layers)):
        raise ValueError("Adapted blocks are not a contiguous run at the top of the model")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), out)
    with open(out_dir / "adapter_config.json", "w") as f:
        json.dump({"fine_tune_type": "lora", "num_layers": num,
                   "lora_parameters": {"rank": lora["rank"], "scale": lora["scale"], "dropout": 0.0,
                                       "keys": sorted(paths)}}, f, indent=1)
    return out_dir


def verify_import(root, src, tokens: int = 16, tol: float = 2e-3) -> float:
    """Compare streamed logits with mlx-lm's own, loading the full model in memory.
    Only possible when the model fits in memory. Returns the largest difference."""
    from mlx_lm.utils import load_model

    from .engine import Trainer

    model, _ = load_model(Path(src))
    vocab = getattr(model.args, "vocab_size", None) or model.args.text_config["vocab_size"]
    x = mx.random.randint(0, vocab, (1, tokens), key=mx.random.key(0))
    ref = model(x).astype(mx.float32)
    tr = Trainer(root)
    got = tr.logits(x).astype(mx.float32)
    diff = float(mx.abs(ref - got).max())
    if diff > tol:
        raise AssertionError(f"Streamed logits differ from mlx-lm by {diff}")
    return diff


def import_peft(adapter_dir, root, system_file=None, log=print) -> dict:
    """Convert a Hugging Face PEFT LoRA adapter into Sundance adapters for ``root``.

    Every adapter tensor is matched to a block and module of the imported model
    and its shape is checked before anything is written. The result is exactly
    W + (alpha / r) * B @ A, the same as PEFT."""
    import re

    from .lora import linear_dims

    adapter_dir, root = Path(adapter_dir), Path(root)
    with open(adapter_dir / "adapter_config.json") as f:
        acfg = json.load(f)
    if acfg.get("peft_type", "LORA") != "LORA":
        raise ValueError(f"Only LoRA adapters are supported, not {acfg.get('peft_type')}")
    for flag in ("use_dora", "use_qalora"):
        if acfg.get(flag):
            raise ValueError(f"{flag} adapters are not supported")
    if acfg.get("rank_pattern") or acfg.get("alpha_pattern"):
        raise ValueError("Adapters with per-module ranks (rank_pattern/alpha_pattern) are not supported")
    if acfg.get("modules_to_save"):
        raise ValueError("Adapters that also replace whole modules (modules_to_save) are not supported")
    r, alpha = int(acfg["r"]), float(acfg["lora_alpha"])
    scale = alpha / (r ** 0.5) if acfg.get("use_rslora") else alpha / r

    store = ShardStore(root)
    if store.manifest.get("arch") not in ("mlx_lm", "native"):
        raise ValueError("Import the base model with `sundance import` first")
    from .engine import stages_from_manifest
    stages = {st.name: st for st in stages_from_manifest(store.manifest)}

    pat = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)\.lora_([AB])(?:\.default)?\.weight$")
    raw = mx.load(str(adapter_dir / "adapter_model.safetensors"))
    pairs, skipped = {}, []
    for k, v in raw.items():
        if any(t in k for t in ("vision", "audio")):
            skipped.append(k)
            continue
        m = pat.search(k)
        if not m:
            raise ValueError(f"Unsupported adapter tensor '{k}' (only LoRA on transformer layers is supported)")
        pairs.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = v

    adapters, targets = {}, set()
    modules_cache = {}
    for (i, path), ab in sorted(pairs.items()):
        if set(ab) != {"A", "B"}:
            raise ValueError(f"Layer {i} {path}: missing lora_A or lora_B")
        shard = f"block_{i:04d}"
        st = stages.get(shard)
        if st is None:
            raise ValueError(f"Adapter has layer {i} but the model has no block {shard}")
        if shard not in modules_cache:
            modules_cache[shard] = dict(st.factory(store.load(shard, lazy=True)).named_modules())
        lin = modules_cache[shard].get(path)
        if lin is None:
            raise ValueError(f"Layer {i}: the model has no module '{path}'")
        in_d, out_d = linear_dims(lin)
        A, B = ab["A"], ab["B"]
        if A.shape != (r, in_d) or B.shape != (out_d, r):
            raise ValueError(f"Layer {i} {path}: adapter shapes {A.shape}/{B.shape} do not fit "
                             f"a {in_d}->{out_d} layer at rank {r}")
        adapters[f"{shard}/{path}.lora_a"] = A.T.astype(mx.float32)
        adapters[f"{shard}/{path}.lora_b"] = B.T.astype(mx.float32)
        targets.add(path)
    mx.eval(list(adapters.values()))
    store.save("adapters", adapters)
    store.commit({"lora": {"rank": r, "scale": scale, "targets": sorted(targets), "num_layers": -1, "seed": 0},
                  "lora_source": {"path": str(adapter_dir), "base": acfg.get("base_model_name_or_path"),
                                  "tensors": len(raw) - len(skipped)}})
    side = root / "source"
    side.mkdir(exist_ok=True)
    for fn in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (adapter_dir / fn).exists():
            shutil.copy2(adapter_dir / fn, side / fn)
    if system_file:
        shutil.copy2(system_file, side / "system_prompt.txt")
    info = {"layers": len({i for i, _ in pairs}), "modules": len(pairs), "targets": sorted(targets),
            "rank": r, "scale": scale, "skipped": len(skipped)}
    log(f"Imported {len(pairs)} adapted modules across {info['layers']} layers "
        f"(rank {r}, scale {scale:g}; targets: {', '.join(sorted(targets))})")
    return info
