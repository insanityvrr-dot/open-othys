"""Edition checks.

Open Sundance (Community) trains on one device: one GPU, or one Apple silicon
Mac. Training across several GPUs or machines is Sundance Enterprise, under a
commercial licence (see LICENSING.md). Using this code on several devices in
production is not permitted by the Business Source License grant.
"""

from __future__ import annotations

import os

EDITION = "community"
SALES = "rsteindesigns@gmail.com"

# Set by torchrun / accelerate / DeepSpeed (WORLD_SIZE) and by MPI launchers.
_LAUNCHER_VARS = ("WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MLX_WORLD_SIZE")


class EditionError(RuntimeError):
    pass


def _message(what: str) -> str:
    return (f"{what}. Open Sundance (Community) trains on one GPU or one Mac. "
            f"Multi-GPU and multi-machine training is Sundance Enterprise: talk to us at {SALES} "
            f"(see LICENSING.md).")


def check_single_device() -> None:
    """Refuse to start as one of several training processes."""
    for var in _LAUNCHER_VARS:
        try:
            n = int(os.environ.get(var, "1"))
        except ValueError:
            continue
        if n > 1:
            raise EditionError(_message(f"Started as one of {n} processes ({var}={n})"))
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            raise EditionError(_message("torch.distributed is running with several processes"))
    except ImportError:
        pass
