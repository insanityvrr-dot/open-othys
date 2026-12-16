import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# SUNDANCE_HIDE_MLX=1 runs the suite as a Windows/Linux machine without MLX would.
if os.environ.get("SUNDANCE_HIDE_MLX"):
    for name in ("mlx", "mlx.core", "mlx.nn", "mlx.utils", "mlx.optimizers", "mlx_lm"):
        sys.modules[name] = None
