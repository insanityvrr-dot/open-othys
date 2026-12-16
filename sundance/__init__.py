"""Sundance: train and fine-tune models bigger than your memory.

Two backends share one on-disk model format:
  * MLX (Apple silicon)            - sundance.Trainer, sundance.create
  * PyTorch (Windows/Linux/macOS)  - sundance.pt.Trainer, sundance.pt.create
Names are imported lazily so `import sundance` works with only one installed.
"""

__version__ = "0.5.0"

_MLX = {"Trainer": ".engine", "create": ".model", "OptConfig": ".optim", "LoRAConfig": ".lora",
        "ShardStore": ".store", "Config": ".config"}

__all__ = list(_MLX) + ["__version__"]


def __getattr__(name):
    if name in _MLX:
        import importlib
        mod = importlib.import_module(_MLX[name], __name__)
        return getattr(mod, name)
    raise AttributeError(name)
