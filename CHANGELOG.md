# Changelog

## 0.6.0

- **Rust core.** Everything that touches the disk now runs in Rust
  (`sundance._core`): the shard file format, streaming writes, crash-safe
  commits and recovery, read-ahead and integrity scans. Directories commit
  with an fsync of the directory itself in durable mode. The PyTorch backend
  reads and writes shards through the core and no longer needs the
  `safetensors` package. Same files as 0.5.0: existing models open unchanged.
- **Licence: Business Source License 1.1** from this version on, with a grant
  for production use on a single device (individuals and companies). Training
  one model across several GPUs or machines needs the commercial Enterprise
  edition. Each version converts to Apache 2.0 four years after release.
  0.5.0 remains available under Apache 2.0.
- Refuses to start as one of several processes (torchrun, MPI and similar),
  pointing to the Enterprise edition.
- Requires Python 3.11 or newer. Prebuilt wheels for macOS (Apple silicon),
  Windows and Linux are attached to each release.
- `sundance soak` no longer crashes writing its report when a phase ran no steps.
- Fix: training with short sequences (32 tokens or fewer) on an Apple GPU no longer
  fails with an MLX attention-kernel error.
- Docs: minimum system requirements in the README (OS, Python, GPU, memory, disk space).

## 0.5.0 — first public release

- **Two backends sharing one model format:** MLX on Apple silicon, PyTorch on
  Windows, Linux and macOS (one CUDA GPU, Apple MPS or CPU). Models move
  between them; training split across backends equals training on one.
- Out-of-core training from scratch with every weight and optimizer moment on
  disk; crash-safe journaled commits; exact resume.
- Mixture-of-experts models with per-expert paging.
- Adapter (LoRA) fine-tuning with the base streamed read-only.
- Micro-batches (`--accumulate`), exact global gradient clipping, time budgets,
  keep-best checkpoints.
- MLX: import of mlx-lm models (Llama, Mistral, Qwen 2/3, Phi-3, OLMo 2,
  StarCoder 2, Cohere, Granite, Gemma 1–4) including quantized ones; PEFT
  adapter import; chat-data fine-tuning with response-only loss; `chat` with
  cached generation; soak testing.
- `sundance verify` checks the engine against in-memory training on your machine.
