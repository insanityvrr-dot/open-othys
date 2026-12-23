"""Command line interface: ``othys <command>``."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

GB = 1 << 30


def _backend(a) -> str:
    """'mlx' on Apple silicon when MLX is installed, otherwise 'torch'."""
    choice = getattr(a, "backend", "auto") or "auto"
    if choice != "auto":
        return choice
    import importlib.util
    import platform
    try:
        has_mlx = importlib.util.find_spec("mlx.core") is not None
    except (ImportError, ValueError):
        has_mlx = False
    if getattr(a, "dir", None):
        from .store import migrate_legacy
        migrate_legacy(a.dir)
    man = Path(getattr(a, "dir", None) or "") / "othys.json"
    if has_mlx and getattr(a, "dir", None) and man.exists():
        try:
            if json.loads(man.read_text()).get("arch") == "mlx_lm":
                return "mlx"                # imported models run on MLX only
        except (OSError, ValueError):
            pass
    if sys.platform == "darwin" and platform.machine() == "arm64" and has_mlx:
        return "mlx"
    if importlib.util.find_spec("torch"):
        return "torch"
    return "mlx"


def _opt(a, manifest):
    from .optim import OptConfig, suggested_lr
    lr, warmup = a.lr, a.warmup
    if lr is None:
        if a.mode == "lora":
            lr = 1e-4
        else:
            cfg = manifest["config"]
            lr = suggested_lr(cfg.get("d_model") or cfg.get("hidden_size") or 1024)
    if warmup is None:
        warmup = min(100, max(1, a.steps // 10))
    print(f"Optimizer {a.optimizer}: learning rate {lr:.2e}, {warmup} warm-up steps")
    return OptConfig(kind=a.optimizer, lr=lr, weight_decay=a.weight_decay,
                     warmup_steps=warmup, total_steps=a.steps if a.cosine else 0, clip=a.clip,
                     clip_mode=a.clip_mode)


def _data(a, store):
    from . import data as D
    man = store.manifest
    cfg = man["config"]
    vocab = cfg.get("vocab_size") or cfg.get("text_config", {}).get("vocab_size", 0)
    if str(a.data).endswith(".jsonl"):
        if man.get("arch") != "mlx_lm":
            sys.exit("Chat (.jsonl) data needs a model imported with `othys import` (it needs the tokenizer)")
        return D.ChatData(a.data, store.root / "source", accumulate=a.accumulate, seed=a.seed, max_len=a.max_len)
    if a.data == "synthetic":
        return D.MarkovData(vocab, a.seq, a.batch, a.seed)
    if a.token_bin:
        return D.token_bin(a.data, a.seq, a.batch, a.token_bin, a.seed)
    tok = a.tokenizer or (store.root / "source" / "tokenizer.json")
    if man.get("arch") == "mlx_lm" or a.tokenizer:
        if not Path(tok).exists():
            sys.exit(f"No tokenizer found at {tok}; pass --tokenizer or --token-bin")
        return D.tokenized_text(tok, a.data, a.seq, a.batch, a.seed, cache_dir=store.root)
    if vocab < 256:
        sys.exit("Byte-level text needs a model with vocab_size >= 256")
    return D.byte_text(a.data, a.seq, a.batch, a.seed)


def cmd_init(a):
    from .config import Config
    if _backend(a) == "torch":
        from .pt import create
    else:
        from .model import create
    if a.params:
        cfg = Config.for_size(a.params, a.vocab, a.experts, a.top_k)
    else:
        cfg = Config(vocab_size=a.vocab, d_model=a.d_model, n_layers=a.layers, n_heads=a.heads,
                     n_experts=a.experts, top_k=a.top_k, seed=a.seed)
    print(f"Creating {cfg.n_params()/1e6:.1f}M parameters ({cfg.n_params()*4/GB:.2f} GB): "
          f"{cfg.n_layers} layers, d_model {cfg.d_model}, {cfg.n_heads} heads"
          + (f", {cfg.n_experts} experts (top {cfg.top_k})" if cfg.n_experts else ""))
    create(a.dir, cfg, progress=lambda i, n: print(f"\r  {i}/{n} stages", end="", flush=True))
    print(f"\nModel written to {a.dir}")


def cmd_import(a):
    from .bridge import import_model, verify_import
    import_model(a.src, a.dir, force=a.force,
                 progress=lambda i, n: print(f"\r  {i}/{n} shards", end="", flush=True))
    print(f"\nImported to {a.dir}")
    if a.verify:
        print(f"Verified against mlx-lm: max logit difference {verify_import(a.dir, a.src):.2e}")


def _auto_cache(store, mode: str) -> float:
    """Training default: keep as much of the base model in memory as is safe
    (45% of RAM leaves room for activations and the system)."""
    import os
    names = store.names()
    weights = sum(store.size(n) for n in names if not n.endswith(".opt") and not n.startswith("adapters"))
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        ram = 16 * GB
    budget = min(weights * 1.05, 0.45 * ram) if mode == "lora" else 0.0
    return budget / GB


def _fmt_hours(sec: float) -> str:
    return f"{sec / 3600:.1f} h" if sec >= 3600 else f"{sec / 60:.0f} min"


def cmd_train(a):
    import json as _json
    from .lora import LoRAConfig
    from .store import ShardStore
    store = ShardStore(a.dir)
    cache = a.cache_gb if a.cache_gb is not None else _auto_cache(store, a.mode)
    lora = LoRAConfig(rank=a.rank, scale=a.scale, num_layers=a.lora_layers,
                      targets=a.lora_targets.split(",") if a.lora_targets else []) if a.mode == "lora" else None
    data = _data(a, store)
    del store
    backend = _backend(a)
    if backend == "torch":
        from .pt import Trainer
        tr = Trainer(a.dir, mode=a.mode, opt=_opt(a, ShardStore(a.dir).manifest), lora=lora, cache_gb=cache,
                     checkpoint_every=a.checkpoint_every, device=a.device, inplace=a.inplace,
                     activations="cpu" if a.activations == "disk" else "device")
        print(f"PyTorch backend on {tr.device}")
    else:
        from .engine import Trainer
        tr = Trainer(a.dir, mode=a.mode, opt=_opt(a, ShardStore(a.dir).manifest), lora=lora, cache_gb=cache,
                     checkpoint_every=a.checkpoint_every, activations=a.activations, inplace=a.inplace)
    evals = None
    if a.eval_data:
        from .data import ChatData
        ev = ChatData(a.eval_data, tr.store.root / "source", max_len=a.max_len, limit=a.eval_examples)
        evals = [ev.example(i) for i in range(len(ev))]
    elif a.eval_every:
        evals = [data.get(10 ** 9 + k) for k in range(4)]
    if hasattr(data, "steps_per_epoch"):
        print(f"{data.steps_per_epoch()} steps per epoch at {a.accumulate} examples per step")
    budget = a.time_budget_hours * 3600 if a.time_budget_hours else None
    clock = Path(a.dir) / "train_time.json"          # time already spent in earlier runs counts too
    spent = _json.loads(clock.read_text())["seconds"] if clock.exists() else 0.0
    if budget:
        if spent:
            print(f"{_fmt_hours(spent)} of the {a.time_budget_hours:g} h budget already used in earlier runs")
        budget -= spent
    best_path = Path(a.dir) / "best.json"
    best = _json.loads(best_path.read_text())["loss"] if best_path.exists() else float("inf")
    start, t0, tokens, times = tr.step, time.time(), 0, []
    print(f"Training {a.dir} ({a.mode}) from step {start} to {a.steps}, {cache:.1f} GB of the model kept in memory"
          + (f", stopping after {a.time_budget_hours:g} h at the latest" if budget else ""))

    def evaluate():
        nonlocal best
        loss = tr.eval_many(evals)
        note = ""
        if loss < best and a.keep_best:
            best = loss
            tr.checkpoint()
            if tr.mode == "lora":
                tr.store.save_direct("adapters.best", dict(tr.adapters))
            if tr.mode == "lora" and tr.store.manifest.get("arch") == "mlx_lm":
                from .bridge import export_adapters
                export_adapters(a.dir, Path(a.dir) / "best-adapters")
            best_path.write_text(_json.dumps({"step": tr.step, "loss": loss}))
            note = "  (best so far, saved)"
        print(f"           held-out loss {loss:.4f}{note}", flush=True)
        return loss

    import signal

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)              # `kill` stops cleanly, like Ctrl-C
    stopped = "steps"
    try:
        while tr.step < a.steps:
            if budget is not None and (budget <= 0 or times):
                avg = sum(times[-10:]) / len(times[-10:]) if times else 0.0
                if time.time() - t0 + avg > budget:
                    stopped = "time budget"
                    break
            loss = tr.train_step([data.get(tr.step, j) for j in range(a.accumulate)])
            times.append(tr.last["seconds"])
            clock.write_text(_json.dumps({"seconds": spent + time.time() - t0}))
            tokens += tr.last["tokens"]
            if tr.step % a.log_every == 0 or tr.step == a.steps:
                l = tr.last
                elapsed = time.time() - t0
                left = (a.steps - tr.step) * sum(times[-10:]) / len(times[-10:])
                if budget:
                    left = min(left, max(0.0, budget - elapsed))
                print(f"step {tr.step:>6}  loss {loss:.4f}  {l['seconds']:.1f}s/step  "
                      f"{tokens / elapsed:.1f} tok/s  read {l['read_bytes'] / GB:.2f} GB  "
                      f"wrote {l['written_bytes'] / GB:.2f} GB  elapsed {_fmt_hours(elapsed)}  "
                      f"left ~{_fmt_hours(left)}", flush=True)
            if evals and a.eval_every and tr.step % a.eval_every == 0:
                evaluate()
    except KeyboardInterrupt:
        stopped = "interrupted"
        print("\nInterrupted; saving a consistent checkpoint...")
    if evals and stopped != "interrupted" and (not a.eval_every or tr.step % a.eval_every):
        evaluate()
    tr.close()
    print(f"Stopped at step {tr.step} ({stopped}) after {_fmt_hours(time.time() - t0)}. "
          f"Total written to disk: {tr.store.stats.bytes_written / GB:.2f} GB")
    if best_path.exists():
        b = _json.loads(best_path.read_text())
        print(f"Best held-out loss {b['loss']:.4f} at step {b['step']}"
              + (f"; adapters in {Path(a.dir) / 'best-adapters'}" if (Path(a.dir) / "best-adapters").exists() else ""))


def cmd_sample(a):
    if _backend(a) == "torch":
        from .pt import Trainer
        tr = Trainer(a.dir, mode="lora" if a.adapters else "full", cache_gb=a.cache_gb, device=a.device)
    else:
        from .engine import Trainer
        tr = Trainer(a.dir, mode="lora" if a.adapters else "full", cache_gb=a.cache_gb)
    man = tr.store.manifest
    tok = None
    if man.get("arch") == "mlx_lm":
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tr.store.root / "source" / "tokenizer.json"))
        ids = tok.encode(a.prompt).ids
    else:
        ids = list(a.prompt.encode("utf-8"))
    ids = ids[-a.context:]
    out = tr.generate(ids, a.tokens, temperature=a.temperature, seed=a.seed)
    print(tok.decode(out) if tok else bytes(i % 256 for i in out).decode("utf-8", errors="replace"))


def cmd_info(a):
    from .store import ShardStore
    s = ShardStore(a.dir)
    m = s.manifest
    names = s.names()
    opt_bytes = sum(s.size(n) for n in names if n.endswith(".opt"))
    total = s.total_bytes()
    print(json.dumps({"path": str(s.root), "arch": m.get("arch"), "step": m.get("step"),
                      "shards": len(names), "weights_gb": round((total - opt_bytes) / GB, 3),
                      "optimizer_state_gb": round(opt_bytes / GB, 3),
                      "config": m.get("config"), "lora": m.get("lora")}, indent=1))


def cmd_verify(a):
    if _backend(a) == "torch":
        from .pt.engine import pick_device
        from .pt.verify import run_all as _run
        dev = str(pick_device(a.device))
        print(f"Checking the PyTorch streaming engine on {dev} against in-memory PyTorch training:")
        res = _run(device=dev)
    else:
        from .verify import run_all
        print("Checking the streaming engine against in-memory MLX training:")
        res = run_all()
    ok = all(p for _, p, _ in res)
    print("All checks passed." if ok else "SOME CHECKS FAILED.")
    sys.exit(0 if ok else 1)


def cmd_bench(a):
    from .bench import A100_SOURCE, disk_speed, matmul_tflops, system_info, torch_matmul_tflops
    print(json.dumps(system_info(), indent=1, default=str))
    for dt in ("float32", "float16"):
        r = torch_matmul_tflops(dt, a.device) if _backend(a) == "torch" else matmul_tflops(dt)
        print(f"matmul {dt}: {r['tflops']:.3g} TFLOPS  |  A100 datasheet {r['a100_tflops']} TFLOPS "
              f"({r['a100_times_faster']:.0f}x faster)")
    d = disk_speed(a.dir, a.mb)
    print(f"disk at {a.dir}: write {d['write_mb_s']:.0f} MB/s, read {d['read_mb_s']:.0f} MB/s")
    print(f"A100 figures: {A100_SOURCE}")


def cmd_soak(a):
    from .soak import run
    rep = run(a.dir, model_gb=a.model_gb, minutes=a.minutes, seq=a.seq, batch=a.batch,
              write_budget_gb=a.write_budget_gb, n_experts=a.experts, keep=a.keep)
    sys.exit(0 if rep["passed"] else 1)


def cmd_export(a):
    from .bridge import export_adapters
    print(f"Adapters written to {export_adapters(a.dir, a.out)} (mlx-lm format)")


def _need_dir(a):
    pass


def main(argv=None):
    p = argparse.ArgumentParser(prog="othys",
                                description="Train and fine-tune models bigger than your memory, on Apple MLX.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="create a new model on disk to train from scratch")
    s.add_argument("dir")
    s.add_argument("--params", type=float, default=0, help="target parameter count, e.g. 2e9 (picks a shape)")
    s.add_argument("--d-model", type=int, default=512)
    s.add_argument("--layers", type=int, default=8)
    s.add_argument("--heads", type=int, default=8)
    s.add_argument("--vocab", type=int, default=256)
    s.add_argument("--experts", type=int, default=0, help="mixture-of-experts feed-forward with this many experts")
    s.add_argument("--top-k", type=int, default=2)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto",
                   help="auto: MLX on Apple silicon, PyTorch elsewhere")
    s.add_argument("--device", default=None, help="PyTorch only: cuda, cuda:1, mps or cpu (one device)")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("import", help="import an mlx-lm model directory without loading it whole")
    s.add_argument("src")
    s.add_argument("dir")
    s.add_argument("--force", action="store_true", help="import a model family that is not yet verified")
    s.add_argument("--verify", action="store_true", help="compare logits with mlx-lm (model must fit in memory)")
    s.set_defaults(fn=cmd_import)

    s = sub.add_parser("train", help="train from scratch, or fine-tune")
    s.add_argument("dir")
    s.add_argument("--data", required=True, help="text file, token file, or 'synthetic'")
    s.add_argument("--tokenizer", help="tokenizer.json (defaults to the imported model's)")
    s.add_argument("--token-bin", metavar="DTYPE", help="treat --data as raw token ids, e.g. uint16")
    s.add_argument("--mode", choices=["full", "lora"], default="full")
    s.add_argument("--steps", type=int, default=1000, help="train until this step number")
    s.add_argument("--batch", type=int, default=4)
    s.add_argument("--seq", type=int, default=256)
    s.add_argument("--lr", type=float, default=None,
                   help="default: scaled to the model's width from scratch, 1e-4 for adapters")
    s.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    s.add_argument("--weight-decay", type=float, default=0.01)
    s.add_argument("--warmup", type=int, default=None, help="default: 100 steps, or a tenth of --steps if fewer")
    s.add_argument("--cosine", action="store_true", help="cosine learning-rate decay over --steps")
    s.add_argument("--clip", type=float, default=1.0, help="gradient-norm clip (0 = off)")
    s.add_argument("--clip-mode", choices=["shard", "global"], default="shard",
                   help="'global' is exact whole-model clipping and costs a second backward pass")
    s.add_argument("--accumulate", type=int, default=1,
                   help="micro-batches per step: more tokens per step for the same disk traffic")
    s.add_argument("--cache-gb", type=float, default=None,
                   help="memory for keeping shards loaded (default: 0 from scratch; for adapters as much of the "
                        "model as fits in 45%% of RAM)")
    s.add_argument("--eval-data", help="held-out .jsonl chat examples for the held-out loss")
    s.add_argument("--eval-examples", type=int, default=None, help="use only the first N held-out examples")
    s.add_argument("--time-budget-hours", type=float, default=None,
                   help="stop cleanly before this much time has passed (resume by running again)")
    s.add_argument("--keep-best", action="store_true",
                   help="whenever the held-out loss improves, save the adapters to DIR/best-adapters")
    s.add_argument("--max-len", type=int, default=4096, help="skip chat examples longer than this many tokens")
    s.add_argument("--lora-targets", help="comma-separated module paths to adapt (default: attention q and v)")
    s.add_argument("--checkpoint-every", type=int, default=1, help="commit to disk every N steps")
    s.add_argument("--activations", choices=["memory", "disk"], default="memory")
    s.add_argument("--inplace", action="store_true", help="overwrite shards directly (half the disk, no crash rollback)")
    s.add_argument("--rank", type=int, default=8)
    s.add_argument("--scale", type=float, default=20.0)
    s.add_argument("--lora-layers", type=int, default=-1, help="adapt only the last N blocks (-1 = all)")
    s.add_argument("--log-every", type=int, default=1)
    s.add_argument("--eval-every", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto",
                   help="auto: MLX on Apple silicon, PyTorch elsewhere")
    s.add_argument("--device", default=None, help="PyTorch only: cuda, cuda:1, mps or cpu (one device)")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("sample", help="generate text (one streamed pass of the model per token)")
    s.add_argument("dir")
    s.add_argument("--prompt", default="\n")
    s.add_argument("--tokens", type=int, default=100)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--context", type=int, default=256)
    s.add_argument("--adapters", action="store_true", help="apply trained adapters")
    s.add_argument("--cache-gb", type=float, default=0.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto",
                   help="auto: MLX on Apple silicon, PyTorch elsewhere")
    s.add_argument("--device", default=None, help="PyTorch only: cuda, cuda:1, mps or cpu (one device)")
    s.set_defaults(fn=cmd_sample)

    s = sub.add_parser("info", help="show a model's size, step and configuration")
    s.add_argument("dir")
    s.set_defaults(fn=cmd_info)

    s = sub.add_parser("export-adapters", help="write trained adapters in mlx-lm format")
    s.add_argument("dir")
    s.add_argument("out")
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("verify", help="check the engine against in-memory MLX training")
    s.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto",
                   help="auto: MLX on Apple silicon, PyTorch elsewhere")
    s.add_argument("--device", default=None, help="PyTorch only: cuda, cuda:1, mps or cpu (one device)")
    s.set_defaults(fn=cmd_verify)

    s = sub.add_parser("bench", help="measure compute and disk speed, next to A100 datasheet figures")
    s.add_argument("--dir", default=".")
    s.add_argument("--mb", type=int, default=1024)
    s.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto",
                   help="auto: MLX on Apple silicon, PyTorch elsewhere")
    s.add_argument("--device", default=None, help="PyTorch only: cuda, cuda:1, mps or cpu (one device)")
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("soak", help="sustained out-of-core training with correctness checks and a report")
    s.add_argument("--dir", default="othys-soak")
    s.add_argument("--model-gb", type=float, default=2.0, help="size of the weights to train out of core")
    s.add_argument("--minutes", type=float, default=15.0)
    s.add_argument("--seq", type=int, default=128)
    s.add_argument("--batch", type=int, default=4)
    s.add_argument("--write-budget-gb", type=float, default=100.0,
                   help="cap on SSD writes during the from-scratch phase")
    s.add_argument("--experts", type=int, default=0)
    s.add_argument("--keep", action="store_true", help="keep the trained model afterwards")
    s.set_defaults(fn=cmd_soak)

    s = sub.add_parser("chat", help="talk to an imported model in the terminal")
    s.add_argument("dir")
    s.add_argument("--prompt", help="ask one question, print the answer and exit")
    s.add_argument("--system", help="system prompt (default: the model's saved one, if any; '' for none)")
    s.add_argument("--system-file", help="read the system prompt from a file")
    s.add_argument("--temperature", type=float, default=0.0, help="0 = always the most likely token")
    s.add_argument("--top-p", type=float, default=1.0)
    s.add_argument("--max-tokens", type=int, default=768)
    s.add_argument("--think", action="store_true", help="let the model reason before answering")
    s.add_argument("--no-adapter", action="store_true", help="ignore imported or trained adapters")
    s.add_argument("--latest", action="store_true",
                   help="use the latest trained adapters instead of the best-scoring ones")
    s.add_argument("--cache-gb", type=float, default=None,
                   help="memory for keeping the model loaded (default: the model's size, up to 60%% of RAM)")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=lambda a: __import__("othys.chat", fromlist=["run"]).run(a))

    s = sub.add_parser("import-peft", help="add a Hugging Face PEFT LoRA adapter to an imported model")
    s.add_argument("adapter", help="folder with adapter_config.json and adapter_model.safetensors")
    s.add_argument("dir", help="the imported base model")
    s.add_argument("--system-file", help="save this as the model's default chat system prompt")
    s.set_defaults(fn=lambda a: __import__("othys.bridge", fromlist=["import_peft"]).import_peft(
        a.adapter, a.dir, system_file=a.system_file))

    a = p.parse_args(argv)
    _need_dir(a)
    try:
        a.fn(a)
    except ModuleNotFoundError as e:
        if e.name and e.name.split(".")[0] in ("mlx", "mlx_lm"):
            sys.exit(f"`othys {a.cmd}` needs the MLX backend, which runs on Apple silicon Macs "
                     f"(missing module: {e.name}). On Windows and Linux use --backend torch where available.")
        if e.name and e.name.split(".")[0] == "torch":
            sys.exit("The PyTorch backend needs PyTorch: pip install \"open-othys[torch]\"")
        raise
    except RuntimeError as e:
        from .edition import EditionError
        if isinstance(e, EditionError):
            sys.exit(str(e))
        raise


if __name__ == "__main__":
    main()
