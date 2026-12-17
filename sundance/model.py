"""Sundance's native decoder-only transformer, built as independent stages."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .config import Config
from .stages import DenseStage, HeadStage, MoEStage
from .store import ShardStore


class KVCache:
    def __init__(self):
        self.k = self.v = None
        self.offset = 0


class Attention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.rope = nn.RoPE(d // n_heads)

    def __call__(self, x, cache: KVCache | None = None):
        B, S, D = x.shape
        H = self.n_heads
        q = self.q(x).reshape(B, S, H, -1).transpose(0, 2, 1, 3)
        k = self.k(x).reshape(B, S, H, -1).transpose(0, 2, 1, 3)
        v = self.v(x).reshape(B, S, H, -1).transpose(0, 2, 1, 3)
        off = cache.offset if cache is not None else 0
        q, k = self.rope(q, offset=off), self.rope(k, offset=off)
        if cache is not None:
            if cache.k is not None:
                k = mx.concatenate([cache.k, k], axis=2)
                v = mx.concatenate([cache.v, v], axis=2)
            cache.k, cache.v, cache.offset = k, v, off + S
        if S > 1 and off:
            raise ValueError("multi-token input after the prompt is not supported")
        scale = (D // H) ** -0.5
        if cache is None and S <= SHORT_SEQ:
            # On Apple GPUs, MLX runs short queries through a "vector" attention
            # kernel that cannot be differentiated. Short sequences are cheap,
            # so compute attention explicitly there (same maths).
            o = _attention(q, k, v, scale)
        else:
            o = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=scale, mask="causal" if S > 1 else None)
        return self.o(o.transpose(0, 2, 1, 3).reshape(B, S, D))


SHORT_SEQ = 32


def _attention(q, k, v, scale):
    """Causal softmax(q k^T * scale) v, computed in float32."""
    S, T = q.shape[2], k.shape[2]
    s = (q.astype(mx.float32) * scale) @ k.astype(mx.float32).swapaxes(-1, -2)
    if S > 1:
        future = mx.triu(mx.ones((S, T), dtype=mx.bool_), k=T - S + 1)
        s = mx.where(future, -mx.inf, s)
    return (mx.softmax(s, axis=-1) @ v.astype(mx.float32)).astype(v.dtype)


class MLP(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.w_in = nn.Linear(d, d_ff, bias=False)
        self.w_out = nn.Linear(d_ff, d, bias=False)

    def __call__(self, x):
        return self.w_out(nn.gelu(self.w_in(x)))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.attn = Attention(cfg.d_model, cfg.n_heads)
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg.d_model, cfg.d_ff)

    def __call__(self, x, cache=None):
        x = x + self.attn(self.norm1(x), cache)
        return x + self.mlp(self.norm2(x))


class AttnBlock(nn.Module):
    """The attention half of a block (used when the feed-forward half is MoE)."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.attn = Attention(cfg.d_model, cfg.n_heads)

    def __call__(self, x, cache=None):
        return x + self.attn(self.norm1(x), cache)


class MoECore(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm = nn.RMSNorm(cfg.d_model)
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)


class Embed(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)

    def __call__(self, tokens):
        return self.tok(tokens)


class Head(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm = nn.RMSNorm(cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def __call__(self, x):
        return self.out(self.norm(x))


LORA_DEFAULT = ("attn.q", "attn.v")


def build_stages(cfg: Config) -> list:
    stages = [DenseStage("embed", lambda _: Embed(cfg), "embed", takes_tokens=True)]
    for i in range(cfg.n_layers):
        if cfg.n_experts:
            stages.append(DenseStage(f"block_{i:04d}.attn", lambda _: AttnBlock(cfg), "attn",
                                     adaptable=True, lora_default=LORA_DEFAULT,
                                     decode_call=lambda m, x, c: m(x, c), new_cache=KVCache))
            stages.append(MoEStage(f"block_{i:04d}.moe", lambda _: MoECore(cfg),
                                   lambda _: MLP(cfg.d_model, cfg.d_ff), cfg.n_experts, cfg.top_k))
        else:
            stages.append(DenseStage(f"block_{i:04d}", lambda _: Block(cfg), "block",
                                     adaptable=True, lora_default=LORA_DEFAULT,
                                     decode_call=lambda m, x, c: m(x, c), new_cache=KVCache))
    stages.append(HeadStage("head", lambda _: Head(cfg), "head"))
    return stages


def create(root, cfg: Config, progress=None) -> ShardStore:
    """Initialise a new model on disk, one shard at a time."""
    store = ShardStore(root, create=True)
    stages = build_stages(cfg)
    for i, st in enumerate(stages):
        mx.random.seed(cfg.seed * 100003 + i)
        st.init(store)
        mx.clear_cache()
        if progress:
            progress(i + 1, len(stages))
    store.manifest.update({"arch": "native", "config": cfg.to_dict(), "step": 0})
    store.write_manifest()
    return store
