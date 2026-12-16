"""Model configuration for Sundance's native transformer (no framework imports,
so it works with either backend)."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Config:
    vocab_size: int = 256
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 0             # 0 -> 4 * d_model
    n_experts: int = 0        # 0 -> dense feed-forward; > 0 -> mixture of experts
    top_k: int = 2
    seed: int = 0

    def __post_init__(self):
        if not self.d_ff:
            self.d_ff = 4 * self.d_model
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head dimension must be even")
        if self.n_experts and not (0 < self.top_k <= self.n_experts):
            raise ValueError("top_k must be between 1 and n_experts")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def n_params(self) -> int:
        d, f, L = self.d_model, self.d_ff, self.n_layers
        attn = 4 * d * d + d
        ff = 2 * d * f
        if self.n_experts:
            per = attn + d + d * self.n_experts + self.n_experts * ff
        else:
            per = attn + d + ff
        return self.vocab_size * d + L * per + d + d * self.vocab_size

    @classmethod
    def for_size(cls, n_params: float, vocab_size: int = 256, n_experts: int = 0, top_k: int = 2):
        """Pick a shape with roughly ``n_params`` parameters."""
        if n_params < 5e7:
            layers = 6
        elif n_params < 5e8:
            layers = 12
        elif n_params < 5e9:
            layers = 24
        else:
            layers = 32
        per_d2 = 4 + 8 * max(1, n_experts)
        d = int((n_params / (layers * per_d2)) ** 0.5)
        d = max(64, (d // 64) * 64)
        heads = max(1, d // 64)
        return cls(vocab_size=vocab_size, d_model=d, n_layers=layers, n_heads=heads,
                   n_experts=n_experts, top_k=top_k)
