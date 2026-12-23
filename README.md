<p align="center">
  <img src="assets/banner.png" alt="Othys: train models bigger than your memory" width="100%">
</p>

<p align="center">
  <a href="https://github.com/insanityvrr-dot/open-othys/actions/workflows/ci.yml"><img alt="tests" src="https://github.com/insanityvrr-dot/open-othys/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSING.md"><img alt="License: BSL 1.1" src="https://img.shields.io/badge/license-BSL%201.1-A044FF"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-36D6FF">
  <img alt="Rust core" src="https://img.shields.io/badge/core-Rust-FF9A3C">
  <img alt="MLX and PyTorch" src="https://img.shields.io/badge/backends-MLX%20%C2%B7%20PyTorch-4F7BFF">
  <img alt="macOS, Windows, Linux" src="https://img.shields.io/badge/runs%20on-macOS%20%C2%B7%20Windows%20%C2%B7%20Linux-00D9F5">
</p>

<p align="center">
  <b>Your model doesn't fit in memory? Train it anyway.</b><br>
  Othys streams a model through your GPU one block at a time,<br>
  so the size you can train is set by your SSD, not your RAM.<br>
  <sub>Formerly <i>Sundance</i>. Website: <a href="https://othys.ai">othys.ai</a></sub>
</p>

<p align="center">
  <a href="#-requirements">Requirements</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="docs/DESIGN.md">Design</a> ·
  <a href="#-editions">Editions</a> ·
  <a href="#-faq">FAQ</a>
</p>

---

## ✨ Why Othys

- **🧠 Bigger than memory.** Weights *and* optimizer state live on disk. Measured: a
  798M-parameter model with **8.9 GB** of training state, trained from scratch at
  **0.46 GB** peak memory.
- **🎯 Same result as ordinary training.** Block-by-block backpropagation is the
  chain rule applied in order. Every release checks gradients and weights against
  in-memory training to within 0.00005, and you can run the same check yourself.
- **🛡️ Crash-safe.** Pull the plug mid-step and the model is at the last step or
  the next one, never in between. Resuming continues the exact same run.
- **🦀 Rust core.** Every byte that touches the disk (the shard format, crash-safe
  commits, recovery, read-ahead, integrity checks) runs in compiled Rust, outside
  Python's global lock. MLX and PyTorch do the maths.
- **🍎🪟🐧 Mac and PC, one format.** MLX on Apple silicon, PyTorch on Windows and
  Linux. Start a model on your MacBook and keep training it on your gaming PC.
- **🧩 Mixture-of-experts paging.** Each expert is its own file; a step only touches
  the experts the batch actually used.
- **🪶 Fine-tune giants.** Stream a quantized 70B model read-only and train small
  adapters on a laptop.

<p align="center">
  <img src="assets/terminal.png" alt="othys verify and a training run in a terminal" width="88%">
</p>

## 💻 Requirements

| | **Apple silicon Mac** (MLX backend) | **Windows or Linux PC** (PyTorch backend) |
|---|---|---|
| Computer | Any Mac with an M-series chip (M1 or newer). Intel Macs are not supported. | 64-bit Windows 10/11 or 64-bit Linux |
| Operating system | macOS 14 Sonoma or newer | Any version the current PyTorch release supports |
| Python | 3.11 or newer, native arm64 (not under Rosetta) | 3.11 or newer |
| GPU | The Mac's built-in GPU | One NVIDIA GPU with a CUDA build of PyTorch (recommended). Runs on the CPU too, slowly. |
| Memory | 8 GB minimum, 16 GB recommended | 8 GB system RAM, plus enough GPU memory for the largest single block (see below) |
| Storage | Internal SSD with room for the model (see below) | NVMe SSD with room for the model (see below) |

AMD GPUs with a ROCm build of PyTorch on Linux use the same code path, but are untested.
Release wheels include the compiled Rust core; building from source also needs a Rust
toolchain ([rustup.rs](https://rustup.rs)).
The Community edition uses one GPU; multi-GPU and multi-machine training is in the
[Enterprise edition](#-editions).

**What has to fit in memory.** Othys holds one block at a time: a transformer layer,
or the embedding or output layer. That block, not the whole model, has to fit in RAM
(Mac) or GPU memory (PC). Training every weight takes about 16 bytes per parameter of
that block, for the weights, gradients and two AdamW moments in float32, plus
activations. Adapter fine-tuning needs far less, because the base model is only read.

**Free SSD space you need:**

| What you're doing | Free space | Example |
|---|---|---|
| Training from scratch | About 12 bytes per parameter (float32 weights + two AdamW moments) | 2B parameters ≈ 24 GB · 7B ≈ 84 GB |
| Adapter (LoRA) fine-tuning | About the size of the base model, plus the original download until you delete it | 31B model in 4-bit: 18 GB download + 20 GB working copy |

An SSD is strongly recommended. Hard drives and network drives work but are much slower,
and training from scratch rewrites the full training state on every step, which uses up
SSD write endurance (see [Honest numbers](#-honest-numbers)).

**Measured on real hardware:** fine-tuning adapters on a 31B model (4-bit) on an M4 Mac
with 16 GB uses 7.2 GB of memory and takes about 6 minutes per step of 4 examples
(about 13 tokens/s).

**Check your machine:** `othys verify` (about a minute) confirms the engine trains
correctly on your hardware, and `othys bench` measures its compute and disk speed.

## 🚀 Quick start

Check the [requirements](#-requirements) first.

```bash
# Apple silicon Mac
pip install "open-othys[import]" --find-links https://github.com/insanityvrr-dot/open-othys/releases/expanded_assets/v0.7.0

# Windows or Linux: install PyTorch for your GPU first (https://pytorch.org/get-started/locally/), then
pip install "open-othys[torch]" --find-links https://github.com/insanityvrr-dot/open-othys/releases/expanded_assets/v0.7.0
```

These install prebuilt wheels from the [latest release](https://github.com/insanityvrr-dot/open-othys/releases).
To build from source instead, install [Rust](https://rustup.rs) and run
`pip install "open-othys[torch] @ git+https://github.com/insanityvrr-dot/open-othys"`.

Check the engine on *your* machine (about a minute), then train:

```bash
othys verify                                       # streamed training vs in-memory training
othys init my-model --params 2e9                   # a 2B-parameter model, written block by block
othys train my-model --data corpus.txt --steps 1000 --accumulate 8
othys sample my-model --prompt "Once upon a time"
```

Press Ctrl-C at any time. Run the same command again and it resumes exactly where it stopped.

## 🔍 How it works

<p align="center">
  <img src="assets/how-it-works.png" alt="Blocks stream from SSD to GPU and back" width="100%">
</p>

1. **Forward.** Load a block from disk, run it, keep its small input, drop its weights.
2. **Loss** at the output head.
3. **Backward.** In reverse, each block recomputes its forward pass, gets the gradients
   for its weights and its input, updates and writes itself back, and passes the
   gradient down.

The cost is one extra forward pass (about 4/3 of ordinary training's arithmetic)
plus disk traffic. The disk side runs in the Rust core: it streams shards in and out,
warms the next block into memory while the current one computes, and commits each
step through a journal so a crash can always be repaired. The full specification is in **[docs/DESIGN.md](docs/DESIGN.md)**:
the correctness argument, storage format, crash-safety protocol, and the memory
and SSD-wear models.

## 🧰 What you can do

| | Apple silicon (MLX) | Windows & Linux (PyTorch) |
|---|:---:|:---:|
| Train from scratch: dense and mixture-of-experts | ✅ | ✅ |
| Adapter (LoRA) fine-tuning | ✅ | ✅ |
| Micro-batches, exact global clipping, time budgets, keep-best | ✅ | ✅ |
| Continue a model trained on the other backend | ✅ | ✅ |
| Import mlx-lm models: Llama, Mistral, Qwen 2/3, Gemma 1–4, Phi-3, OLMo 2, Granite, Cohere, StarCoder 2 (incl. 4/8-bit) | ✅ | coming |
| Hugging Face PEFT adapters, chat-data fine-tuning, `othys chat` | ✅ | coming |

### Fine-tune a model bigger than memory (Mac)

```bash
othys import ~/models/Llama-3.3-70B-Instruct-4bit llama70b
othys train llama70b --mode lora --data chats.jsonl --eval-data eval.jsonl \
    --accumulate 4 --steps 1000 --keep-best --time-budget-hours 48
othys chat llama70b
```

Chat data (`{"messages": [...]}` per line) is rendered with the model's own chat
template, and only the replies count towards the loss.

### Pick the backend and GPU yourself

```bash
othys train my-model --data corpus.txt --backend torch --device cuda
```

## 📏 Honest numbers

- **Othys changes how big a model fits, not how fast your chip computes.** Run
  `othys bench` to see your machine's compute and disk speed.
- **Training from scratch rewrites the model every step.** AdamW writes about 3× the
  weights per step: 30 GB for a 10 GB model. Use `--accumulate`, a cache with
  `--checkpoint-every`, mixture-of-experts models, or adapters to spare your SSD.
- **Adapter fine-tuning writes almost nothing,** which is why it's the way to work
  with very large models.
- **Tested on every commit** on macOS, Linux and Windows. PyTorch runs on the CPU in
  CI. On an NVIDIA GPU, run `othys verify --backend torch --device cuda` and tell
  us how it went.

## 🔁 Run what you train with Magnitude

Othys trains; [Magnitude](https://github.com/magnitudedev/magnitude) runs big models on everyday Macs and PCs by spreading them across GPU, RAM and SSD. Our fork, [othys-magnitude](https://github.com/insanityvrr-dot/othys-magnitude), has a step-by-step guide: fine-tune with Othys, fuse, convert to GGUF, and serve it with Magnitude.


## 🏢 Editions

| | **Community** | **Enterprise** |
|---|---|---|
| | this repository | commercial licence |
| Licence | Business Source License 1.1: free, in production too, on one device, for individuals and companies | Commercial agreement |
| Hardware | One GPU, or one Mac | Many GPUs and machines: workstations, clusters, data centres |
| Fault tolerance | Crash-safe on one machine | Machines join, leave or fail mid-run without losing progress |
| Support | GitHub issues | Direct support and deployment help |

Running on more than one GPU? **Talk to us before you buy:** rsteindesigns@gmail.com. Details are in [LICENSING.md](LICENSING.md).

## ❓ FAQ

<details>
<summary><b>Is it really the same as normal training?</b></summary>

Yes, up to floating-point rounding. The algorithm is reverse-mode differentiation
applied one block at a time; the argument is in [docs/DESIGN.md](docs/DESIGN.md#43-correctness).
The test suite compares losses and every weight with in-memory training after
several steps: dense and mixture-of-experts models, adapters, micro-batches,
clipping, resuming and crash recovery. `othys verify` runs those checks on your machine.
</details>

<details>
<summary><b>How fast is it?</b></summary>

Compute-bound steps run at your chip's normal speed plus about a third for the
recomputed forward pass. Disk-bound steps are limited by your SSD's read and
write speed. Use `--accumulate` to get more tokens out of every pass over the disk.
</details>

<details>
<summary><b>Will it wear out my SSD?</b></summary>

Training from scratch can: each AdamW step writes about three times the model's
size. The design doc has the wear model and the settings that cut writes by ten
times or more. Adapter fine-tuning doesn't write the base model at all.
</details>

<details>
<summary><b>Can I move a model between my Mac and my PC?</b></summary>

Yes. Both backends read and write the same files with the same names and maths.
The test suite trains half the steps on MLX and half on PyTorch and checks the
result against training on one.
</details>

<details>
<summary><b>Can my company use it for free?</b></summary>

Yes, on one device: one GPU, one Mac or one computer's CPU, in production and
commercially. Running several separate jobs, each on its own device, is fine too.
Training one model across several GPUs or machines, or offering Othys as a
hosted service, needs the Enterprise licence. The details are in [LICENSING.md](LICENSING.md).
</details>

<details>
<summary><b>Is it open source?</b></summary>

It's source available: all the code is public, and you can read, modify and
redistribute it. Version 0.6.0 and later are under the Business Source License 1.1,
which limits production use to one device, so it isn't "open source" in the
official sense yet. Each version becomes Apache 2.0 four years after its release,
and version 0.5.0 is Apache 2.0 already.
</details>

## 🤝 Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). With
[Rust](https://rustup.rs) installed, run the tests with
`pip install -e ".[dev,torch]" && cargo test --no-default-features && pytest`.

<p align="center">
  <b>If Othys helps you train something you couldn't before, give it a ⭐. It helps other people find it.</b>
</p>

---

<p align="center">
  <sub>Business Source License 1.1 · Copyright 2026 The Tinker Group LLC · <a href="LICENSING.md">Licensing</a> · <a href="NOTICE">NOTICE</a></sub>
</p>
