"""Soak test: sustained out-of-core training with correctness and integrity checks.

Phases
  1. hardware     measured compute and disk speed, next to A100 datasheet figures
  2. self-checks  streaming engine vs in-memory MLX training, resume, crash recovery
  3. learning     a small model trained from scratch must approach the data's loss floor
  4. from-scratch a large model trained with every weight and moment on disk
  5. restart      close and reopen mid-run; evaluation loss must be bit-identical
  6. fine-tune    adapter training with the large model streamed read-only
  7. integrity    every shard re-read and checked for non-finite values

The from-scratch phase rewrites the whole model every step, so it is capped by a
write budget to protect the SSD.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import __version__
from .bench import A100_SOURCE, disk_speed, matmul_tflops, peak_rss_bytes, system_info
from .data import MarkovData
from .engine import Trainer
from .lora import LoRAConfig
from .model import Config, create
from .optim import OptConfig, suggested_lr
from .store import ShardStore
from .verify import run_all

GB = 1 << 30


def _pct(xs, q):
    return float(np.percentile(xs, q)) if len(xs) else float("nan")


def _scan(root) -> dict:
    """Re-read every shard from disk and look for NaN/Inf."""
    store = ShardStore(root)
    bad, n, total = [], 0, 0
    for name in store.names():
        flat = store.load(name)
        for k, v in flat.items():
            if v.dtype in (mx.float32, mx.float16, mx.bfloat16):
                if not bool(mx.all(mx.isfinite(v)).item()):
                    bad.append(f"{name}:{k}")
        n += 1
        total += store.size(name)
        del flat
        mx.clear_cache()
    return {"shards": n, "bytes": total, "non_finite": bad}


def run(workdir, model_gb: float = 2.0, minutes: float = 15.0, seq: int = 128, batch: int = 4,
        write_budget_gb: float = 100.0, n_experts: int = 0, keep: bool = False, log=print) -> dict:
    if model_gb < 0.25:
        raise ValueError("model_gb must be at least 0.25 for the memory check to be meaningful")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    deadline = t_start + minutes * 60
    rep = {"sundance": __version__, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "settings": {"model_gb": model_gb, "minutes": minutes, "seq": seq, "batch": batch,
                        "write_budget_gb": write_budget_gb, "n_experts": n_experts},
           "checks": []}

    def check(name, ok, detail):
        """``ok`` may be None for a check that could not be evaluated."""
        rep["checks"].append({"name": name, "passed": None if ok is None else bool(ok), "detail": detail})
        log(f"  [{'SKIP' if ok is None else 'PASS' if ok else 'FAIL'}] {name}: {detail}")

    # 1 ---------------------------------------------------------------- hardware
    log("1/7 hardware")
    rep["system"] = system_info()
    rep["compute"] = [matmul_tflops("float32"), matmul_tflops("float16")]
    rep["disk"] = disk_speed(workdir, 1024)
    for c in rep["compute"]:
        log(f"  matmul {c['dtype']}: {c['tflops']:.3g} TFLOPS "
            f"(A100 datasheet {c['a100_tflops']} -> A100 is {c['a100_times_faster']:.0f}x faster)")
    log(f"  disk: write {rep['disk']['write_mb_s']:.0f} MB/s, read {rep['disk']['read_mb_s']:.0f} MB/s")

    # 2 -------------------------------------------------------------- self-checks
    log("2/7 self-checks against in-memory MLX training")
    for name, ok, detail in run_all(workdir / "verify", log=lambda *_: None):
        check(name, ok, detail)
    shutil.rmtree(workdir / "verify", ignore_errors=True)

    # 3 ----------------------------------------------------------------- learning
    log("3/7 learning check (small model, from scratch)")
    root = workdir / "learn"
    shutil.rmtree(root, ignore_errors=True)
    create(root, Config(vocab_size=64, d_model=64, n_layers=2, n_heads=4))
    data = MarkovData(64, 32, 16)
    with Trainer(root, opt=OptConfig(lr=3e-3, warmup_steps=10), cache_gb=1, checkpoint_every=50) as tr:
        first = tr.eval_loss(*data.get(10**6))
        losses = [tr.train_step(*data.get(s)) for s in range(300)]
        final = tr.eval_loss(*data.get(10**6))
    rep["learning"] = {"initial_loss": first, "final_held_out_loss": final, "floor": data.floor,
                       "chance": math.log(64)}
    check("learns_from_scratch", final < data.floor + 0.35 and all(math.isfinite(l) for l in losses),
          f"held-out loss {first:.2f} -> {final:.2f} (chance {math.log(64):.2f}, floor {data.floor:.2f})")
    shutil.rmtree(root, ignore_errors=True)

    # 4 ------------------------------------------------------- from-scratch, large
    log(f"4/7 from-scratch training, {model_gb:g} GB of weights on disk")
    root = workdir / "model"
    shutil.rmtree(root, ignore_errors=True)
    cfg = Config.for_size(model_gb * GB / 4, vocab_size=256, n_experts=n_experts)
    t0 = time.time()
    create(root, cfg)
    weights_bytes = ShardStore(root).total_bytes()
    log(f"  created {cfg.n_params()/1e6:.0f}M parameters ({weights_bytes/GB:.2f} GB, "
        f"{cfg.n_layers} layers, d_model {cfg.d_model}) in {time.time()-t0:.0f}s")
    data = MarkovData(256, seq, batch)
    held = data.get(10**6)
    opt = OptConfig(lr=suggested_lr(cfg.d_model), warmup_steps=10, clip=1.0)
    scratch_deadline = t_start + (deadline - t_start) * 0.55
    steps = []
    mx.clear_cache()
    mx.reset_peak_memory()
    tr = Trainer(root, opt=opt)
    loss_before = tr.eval_loss(*held)
    budget = write_budget_gb * GB
    stopped = "time"
    while time.time() < scratch_deadline:
        if tr.store.stats.bytes_written + 3.2 * weights_bytes > budget:
            stopped = "write budget"
            break
        tr.train_step(*data.get(tr.step))
        steps.append(dict(tr.last))
        if tr.step == 1 or tr.step % 5 == 0:
            log(f"  step {tr.step}: loss {tr.last['loss']:.3f}, {tr.last['seconds']:.1f}s, "
                f"read {tr.last['read_bytes']/GB:.2f} GB, wrote {tr.last['written_bytes']/GB:.2f} GB")
    peak_scratch = mx.get_peak_memory()
    loss_mid = tr.eval_loss(*held)
    scratch_written = tr.store.stats.bytes_written
    state_bytes = tr.store.total_bytes()
    n_scratch = tr.step
    tr.close()
    secs = [s["seconds"] for s in steps[1:]] or [s["seconds"] for s in steps]
    rep["from_scratch"] = {
        "parameters": cfg.n_params(), "config": cfg.to_dict(), "weights_bytes": weights_bytes,
        "training_state_bytes": state_bytes, "steps": n_scratch, "stopped_by": stopped,
        "tokens_per_step": seq * batch, "loss_before": loss_before, "loss_after": loss_mid,
        "step_seconds_median": _pct(secs, 50), "step_seconds_p95": _pct(secs, 95),
        "tokens_per_second": seq * batch / _pct(secs, 50) if secs else None,
        "peak_mlx_memory_bytes": peak_scratch, "bytes_written": scratch_written,
        "written_per_step_bytes": scratch_written / max(1, n_scratch),
        "io_fraction": (sum(s["read_s"] + s["write_s"] for s in steps) / sum(s["seconds"] for s in steps))
        if steps else None,
    }
    fs = rep["from_scratch"]
    check("from_scratch_ran", n_scratch >= 2, f"{n_scratch} steps, stopped by {stopped}")
    check("memory_below_model_size", peak_scratch < 0.6 * weights_bytes,
          f"peak MLX memory {peak_scratch/GB:.2f} GB vs {weights_bytes/GB:.2f} GB of weights "
          f"and {state_bytes/GB:.2f} GB of training state on disk")
    check("from_scratch_losses_finite", all(math.isfinite(s["loss"]) for s in steps), "all step losses finite")
    check("from_scratch_loss_improves", (loss_mid < loss_before) if n_scratch >= 10 else None,
          f"held-out loss {loss_before:.3f} -> {loss_mid:.3f} after {n_scratch} steps"
          + ("" if n_scratch >= 10 else " (fewer than 10 steps, still in warm-up: not judged)"))

    # 5 ------------------------------------------------------------------ restart
    log("5/7 restart drill")
    tr = Trainer(root, opt=opt)
    loss_reopened = tr.eval_loss(*held)
    check("restart_is_bit_identical", tr.step == n_scratch and loss_reopened == loss_mid,
          f"reopened at step {tr.step}; held-out loss {loss_reopened!r} vs {loss_mid!r} before closing")
    tr.close()

    # 6 ----------------------------------------------------------------- fine-tune
    log("6/7 adapter fine-tuning with the model streamed read-only")
    mx.clear_cache()
    mx.reset_peak_memory()
    tr = Trainer(root, mode="lora", lora=LoRAConfig(rank=8, scale=4.0),
                 opt=OptConfig(lr=1e-3, weight_decay=0.0, warmup_steps=5), checkpoint_every=10)
    ft_data = MarkovData(256, seq, batch, seed=1)          # a different task from phase 4
    ft_held = ft_data.get(10**6)
    ft_before = tr.eval_loss(*ft_held)
    ft_steps = []
    while time.time() < deadline or len(ft_steps) < 3:
        tr.train_step(*ft_data.get(len(ft_steps)))
        ft_steps.append(dict(tr.last))
        if len(ft_steps) == 1 or len(ft_steps) % 10 == 0:
            log(f"  step {len(ft_steps)}: loss {tr.last['loss']:.3f}, {tr.last['seconds']:.1f}s")
    ft_after = tr.eval_loss(*ft_held)
    peak_ft = mx.get_peak_memory()
    ft_written = tr.store.stats.bytes_written
    adapter_params = sum(v.size for v in tr.adapters.values())
    tr.close()
    secs = [s["seconds"] for s in ft_steps[1:]] or [s["seconds"] for s in ft_steps]
    rep["fine_tune"] = {
        "steps": len(ft_steps), "adapter_parameters": adapter_params,
        "loss_before": ft_before, "loss_after": ft_after,
        "step_seconds_median": _pct(secs, 50), "step_seconds_p95": _pct(secs, 95),
        "tokens_per_second": seq * batch / _pct(secs, 50),
        "peak_mlx_memory_bytes": peak_ft, "bytes_written": ft_written,
    }
    check("fine_tune_loss_improves", ft_after < ft_before,
          f"held-out loss {ft_before:.3f} -> {ft_after:.3f} after {len(ft_steps)} steps")
    check("fine_tune_writes_only_adapters", ft_written < 0.02 * weights_bytes + 64 * 2**20,
          f"{ft_written/2**20:.1f} MB written in total vs {weights_bytes/GB:.2f} GB of base weights")
    check("fine_tune_memory_below_model_size", peak_ft < 0.6 * weights_bytes,
          f"peak MLX memory {peak_ft/GB:.2f} GB")
    steady = [s["seconds"] for s in ft_steps[1:]]
    if len(steady) >= 20:
        a, b = np.median(steady[: len(steady) // 4]), np.median(steady[-len(steady) // 4:])
        check("no_slowdown_over_time", b < 1.5 * a, f"median step {a:.2f}s early vs {b:.2f}s late")

    # 7 ---------------------------------------------------------------- integrity
    log("7/7 integrity scan")
    scan = _scan(root)
    rep["integrity"] = scan
    check("all_shards_finite", not scan["non_finite"],
          f"{scan['shards']} shards, {scan['bytes']/GB:.2f} GB re-read, "
          f"{len(scan['non_finite'])} tensors with NaN/Inf")

    rep["peak_rss_bytes"] = peak_rss_bytes()
    rep["elapsed_minutes"] = (time.time() - t_start) / 60
    rep["passed"] = all(c["passed"] is not False for c in rep["checks"])
    per_step = fs["written_per_step_bytes"]
    if fs["step_seconds_median"] and fs["step_seconds_median"] == fs["step_seconds_median"]:
        rep["ssd_wear"] = {"from_scratch_tb_per_day": per_step * 86400 / fs["step_seconds_median"] / 1e12}
    f32 = rep["compute"][0]
    f16 = rep["compute"][1]
    rep["a100_comparison"] = {
        "source": A100_SOURCE,
        "this_machine_fp32_tflops": f32["tflops"], "this_machine_fp16_tflops": f16["tflops"],
        "a100_fp32_times_faster": f32["a100_times_faster"],
        "a100_mixed_precision_times_faster": 312.0 / max(f32["tflops"], f16["tflops"]),
        "parity": False,
    }
    (workdir / "soak_report.json").write_text(json.dumps(rep, indent=1, default=str))
    (workdir / "soak_report.md").write_text(render(rep))
    if not keep:
        shutil.rmtree(root, ignore_errors=True)
    log(f"\n{'PASSED' if rep['passed'] else 'FAILED'}: {_tally(rep)}. Report: {workdir / 'soak_report.md'}")
    return rep


def _tally(rep: dict) -> str:
    cs = rep["checks"]
    p = sum(c["passed"] is True for c in cs)
    f = sum(c["passed"] is False for c in cs)
    k = sum(c["passed"] is None for c in cs)
    return f"{p} passed, {f} failed" + (f", {k} not judged" if k else "")


def render(rep: dict) -> str:
    fs, ft, sysi = rep["from_scratch"], rep["fine_tune"], rep["system"]
    a = rep["a100_comparison"]
    L = [f"# Sundance {rep['sundance']} soak report", "",
         f"**Result: {'PASSED' if rep['passed'] else 'FAILED'}** ({_tally(rep)}) "
         f"in {rep['elapsed_minutes']:.1f} minutes, started {rep['started']}.", "",
         "## Machine", "",
         f"- {sysi.get('platform')} ({sysi.get('machine')}), {sysi.get('ram_gb', '?')} GB RAM",
         f"- MLX {sysi.get('mlx')} on {sysi.get('device')}",
         f"- Disk: write {rep['disk']['write_mb_s']:.0f} MB/s, read {rep['disk']['read_mb_s']:.0f} MB/s", "",
         "## Checks", "", "| Check | Result | Detail |", "|---|---|---|"]
    for c in rep["checks"]:
        mark = "not judged" if c["passed"] is None else "pass" if c["passed"] else "**FAIL**"
        L.append(f"| {c['name']} | {mark} | {c['detail']} |")
    L += ["", "## Training from scratch, out of core", "",
          f"- Model: {fs['parameters']/1e6:.0f}M parameters, {fs['weights_bytes']/GB:.2f} GB of weights, "
          f"{fs['training_state_bytes']/GB:.2f} GB with optimizer state",
          f"- Peak MLX memory: {fs['peak_mlx_memory_bytes']/GB:.2f} GB "
          f"({100*fs['peak_mlx_memory_bytes']/fs['weights_bytes']:.0f}% of the weights)",
          f"- {fs['steps']} steps (stopped by {fs['stopped_by']}), median {fs['step_seconds_median']:.1f} s/step, "
          f"{fs['tokens_per_second']:.1f} tokens/s",
          f"- Held-out loss {fs['loss_before']:.3f} -> {fs['loss_after']:.3f}",
          f"- Disk traffic: {fs['written_per_step_bytes']/GB:.2f} GB written per step; "
          f"{100*(fs['io_fraction'] or 0):.0f}% of step time was disk I/O"]
    if "ssd_wear" in rep:
        L.append(f"- At this rate, continuous from-scratch training writes about "
                 f"{rep['ssd_wear']['from_scratch_tb_per_day']:.1f} TB per day to the SSD")
    L += ["", "## Adapter fine-tuning, base model streamed read-only", "",
          f"- {ft['adapter_parameters']/1e6:.2f}M trainable adapter parameters",
          f"- Peak MLX memory: {ft['peak_mlx_memory_bytes']/GB:.2f} GB",
          f"- {ft['steps']} steps, median {ft['step_seconds_median']:.1f} s/step, "
          f"{ft['tokens_per_second']:.1f} tokens/s",
          f"- Held-out loss {ft['loss_before']:.3f} -> {ft['loss_after']:.3f}",
          f"- Total written to disk: {ft['bytes_written']/2**20:.1f} MB", "",
          "## Compared with an NVIDIA A100", "",
          f"- Measured matrix-multiply throughput here: {a['this_machine_fp32_tflops']:.3g} TFLOPS (float32), "
          f"{a['this_machine_fp16_tflops']:.3g} TFLOPS (float16)",
          f"- A100 datasheet: 19.5 TFLOPS (FP32), 312 TFLOPS (FP16/BF16 Tensor Core)",
          f"- The A100 is about {a['a100_fp32_times_faster']:.0f}x faster in float32 and about "
          f"{a['a100_mixed_precision_times_faster']:.0f}x faster in the mixed precision it trains in",
          "- **A100 parity: not met.** Sundance lets this machine train models that do not fit in its "
          "memory; it does not change how fast the chip computes.", "",
          f"Source for A100 figures: {a['source']}.", ""]
    return "\n".join(L)
