"""Sundance's native transformer in PyTorch.

Parameter names, shapes and maths match ``sundance/model.py`` (MLX) exactly, so
the same shards can be trained by either backend.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Config


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


def rope(x, offset: int = 0, base: float = 10000.0):
    """Rotary embedding, non-interleaved (first half / second half), as mlx.nn.RoPE."""
    d = x.shape[-1]
    half = d // 2
    pos = torch.arange(offset, offset + x.shape[-2], device=x.device, dtype=torch.float32)
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    th = pos[:, None] * inv[None]
    c, s = th.cos().to(x.dtype), th.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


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

    def forward(self, x, cache: KVCache | None = None):
        B, S, D = x.shape
        H = self.n_heads
        q = self.q(x).view(B, S, H, -1).transpose(1, 2)
        k = self.k(x).view(B, S, H, -1).transpose(1, 2)
        v = self.v(x).view(B, S, H, -1).transpose(1, 2)
        off = cache.offset if cache is not None else 0
        q, k = rope(q, off), rope(k, off)
        if cache is not None:
            if cache.k is not None:
                k = torch.cat([cache.k, k], dim=2)
                v = torch.cat([cache.v, v], dim=2)
            cache.k, cache.v, cache.offset = k, v, off + S
        if S > 1 and off:
            raise ValueError("multi-token input after the prompt is not supported")
        o = F.scaled_dot_product_attention(q, k, v, is_causal=S > 1, scale=(D // H) ** -0.5)
        return self.o(o.transpose(1, 2).reshape(B, S, D))


class MLP(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.w_in = nn.Linear(d, d_ff, bias=False)
        self.w_out = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        return self.w_out(F.gelu(self.w_in(x)))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg.d_model, cfg.n_heads)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg.d_model, cfg.d_ff)

    def forward(self, x, cache=None):
        x = x + self.attn(self.norm1(x), cache)
        return x + self.mlp(self.norm2(x))


class AttnBlock(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg.d_model, cfg.n_heads)

    def forward(self, x, cache=None):
        return x + self.attn(self.norm1(x), cache)


class MoECore(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm = RMSNorm(cfg.d_model)
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)

    def forward(self, x):
        xn = self.norm(x)
        return xn, self.router(xn)


class Embed(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)

    def forward(self, tokens):
        return self.tok(tokens)


class Head(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm = RMSNorm(cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, x):
        return self.out(self.norm(x))


def init_like_mlx(module: nn.Module, gen: torch.Generator) -> None:
    """Initialise as mlx.nn does: Linear ~ U(+-1/sqrt(in)), Embedding ~ N(0, 1/sqrt(d)), norms at 1."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            s = m.in_features ** -0.5
            with torch.no_grad():
                m.weight.uniform_(-s, s, generator=gen)
        elif isinstance(m, nn.Embedding):
            with torch.no_grad():
                m.weight.normal_(0.0, m.embedding_dim ** -0.5, generator=gen)
        elif isinstance(m, RMSNorm):
            with torch.no_grad():
                m.weight.fill_(1.0)
