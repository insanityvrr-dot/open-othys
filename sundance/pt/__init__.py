"""Sundance on PyTorch: Windows, Linux and macOS, one GPU (CUDA or Apple MPS) or the CPU.

Same on-disk format as the MLX backend, so models move between the two.
"""

from .engine import Trainer, create, pick_device  # noqa: F401
