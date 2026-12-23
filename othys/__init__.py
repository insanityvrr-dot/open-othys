"""Othys: train and fine-tune models bigger than your memory.

Two backends share one on-disk model format:
  * MLX (Apple silicon)            - othys.Trainer, othys.create
  * PyTorch (Windows/Linux/macOS)  - othys.pt.Trainer, othys.pt.create
Names are imported lazily so `import othys` works with only one installed.
"""

__version__ = "0.7.1"

_MLX = {"Trainer": ".engine", "create": ".model", "OptConfig": ".optim", "LoRAConfig": ".lora",
        "ShardStore": ".store", "Config": ".config"}

__all__ = list(_MLX) + ["__version__"]


def __getattr__(name):
    if name in _MLX:
        import importlib
        mod = importlib.import_module(_MLX[name], __name__)
        return getattr(mod, name)
    raise AttributeError(name)
