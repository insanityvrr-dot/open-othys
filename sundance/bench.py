"""Hardware measurements used to put Sundance's numbers in context."""

from __future__ import annotations

import os
import platform
import time
from pathlib import Path

# NVIDIA A100 datasheet peak figures (TFLOPS).
# https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
A100_TFLOPS = {"float32": 19.5, "float16": 312.0}
A100_SOURCE = "NVIDIA A100 datasheet (FP32 19.5 TFLOPS; FP16/BF16 Tensor Core 312 TFLOPS)"


def system_info() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version()}
    try:
        import mlx.core as mx
        info["mlx"], info["device"] = mx.__version__, str(mx.default_device())
    except ImportError:
        pass
    try:
        info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        pass
    try:
        import mlx.core as mx
        d = mx.device_info()
        for k in ("device_name", "architecture", "memory_size", "max_recommended_working_set_size"):
            if k in d:
                info[k] = d[k]
    except Exception:
        pass
    return info


def torch_matmul_tflops(dtype: str = "float32", device: str | None = None, seconds: float = 2.0) -> dict:
    """Measured matrix-multiply throughput with PyTorch on one device."""
    import torch
    from .pt.engine import pick_device
    dev = pick_device(device)
    dt = getattr(torch, dtype)

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elif dev.type == "mps":
            torch.mps.synchronize()

    n = 1024
    while True:
        a = torch.randn(n, n, device=dev, dtype=dt)
        b = torch.randn(n, n, device=dev, dtype=dt)
        a @ b
        sync()
        t0 = time.perf_counter()
        a @ b
        sync()
        one = time.perf_counter() - t0
        if one > 0.02 or n >= 8192:
            break
        n *= 2
    reps = max(3, int(seconds / max(one, 1e-6)))
    t0 = time.perf_counter()
    for _ in range(reps):
        a @ b
    sync()
    dt_s = time.perf_counter() - t0
    tflops = 2 * n ** 3 * reps / dt_s / 1e12
    ref = A100_TFLOPS.get(dtype)
    return {"dtype": dtype, "device": str(dev), "n": n, "tflops": tflops, "a100_tflops": ref,
            "a100_times_faster": (ref / tflops) if ref else None}


def matmul_tflops(dtype: str = "float32", seconds: float = 2.0) -> dict:
    """Measured dense matrix-multiply throughput on the default MLX device."""
    import mlx.core as mx
    dt = getattr(mx, dtype)
    n = 1024
    while True:
        a = mx.random.normal((n, n)).astype(dt)
        b = mx.random.normal((n, n)).astype(dt)
        mx.eval(a, b)
        mx.eval(a @ b)                                   # warm-up
        t0 = time.perf_counter()
        mx.eval(a @ b)
        one = time.perf_counter() - t0
        if one > 0.02 or n >= 8192:
            break
        n *= 2
    reps = max(3, int(seconds / max(one, 1e-6)))
    t0 = time.perf_counter()
    for _ in range(reps):
        mx.eval(a @ b)
    dt_s = time.perf_counter() - t0
    mx.clear_cache()
    tflops = 2 * n ** 3 * reps / dt_s / 1e12
    ref = A100_TFLOPS.get(dtype)
    return {"dtype": dtype, "n": n, "tflops": tflops,
            "a100_tflops": ref, "a100_times_faster": (ref / tflops) if ref else None}


def disk_speed(directory, mb: int = 1024) -> dict:
    """Sequential write and read speed of the drive holding ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".sundance_disk_test"
    chunk = os.urandom(8 << 20)
    n = max(1, mb // 8)
    t0 = time.perf_counter()
    with open(path, "wb", buffering=0) as f:
        for _ in range(n):
            f.write(chunk)
        os.fsync(f.fileno())
    w = time.perf_counter() - t0
    t0 = time.perf_counter()
    with open(path, "rb", buffering=0) as f:
        buf = bytearray(8 << 20)
        while f.readinto(buf):
            pass
    r = time.perf_counter() - t0
    path.unlink()
    size = n * 8
    return {"mb": size, "write_mb_s": size / w, "read_mb_s": size / r,
            "note": "read speed may be inflated by the OS file cache"}


def peak_rss_bytes() -> int:
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v if platform.system() == "Darwin" else v * 1024
