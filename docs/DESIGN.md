# Sundance design

This document specifies how Sundance works: its goals, its storage format, the
algorithms it runs, why they produce the same results as ordinary training,
and the cost model that governs what it can do on a given machine.

**Contents**

1. [Goals and non-goals](#1-goals-and-non-goals)
2. [System overview](#2-system-overview)
3. [Storage format](#3-storage-format)
4. [Block-streamed training](#4-block-streamed-training)
5. [Optimizer](#5-optimizer)
6. [Transactions and crash safety](#6-transactions-and-crash-safety)
7. [Determinism and resumption](#7-determinism-and-resumption)
8. [Memory model](#8-memory-model)
9. [Disk I/O and wear model](#9-disk-io-and-wear-model)
10. [Mixture-of-experts paging](#10-mixture-of-experts-paging)
11. [Low-rank adapters](#11-low-rank-adapters)
12. [Chat fine-tuning](#12-chat-fine-tuning)
13. [Generation](#13-generation)
14. [Backends](#14-backends)
15. [Verification](#15-verification)
16. [Editions](#16-editions)
17. [Limitations](#17-limitations)

---

## 1. Goals and non-goals

| | Goal | How it is met |
|---|---|---|
| G1 | Train models whose weights and optimizer state do not fit in memory | Weights live on disk as per-block shards; only one block is in memory at a time (§4, §8) |
| G2 | Exactness: the same gradients and updates as ordinary training | Block-streamed backpropagation is the chain rule applied block by block (§4.3) |
| G3 | Crash safety: no state between two steps is ever visible | Journaled two-phase commit of staged shards (§6) |
| G4 | Determinism: a resumed run equals an uninterrupted one | Batches are pure functions of (seed, step, micro-batch) (§7) |
| G5 | Portability: one model format across Apple silicon and Windows/Linux GPUs | Two backends, identical names, shapes and maths (§14) |
| G6 | Simplicity: plain files a person can inspect | safetensors shards and a JSON manifest (§3) |

**Non-goals.** Sundance does not make a chip compute faster. Every step does
the same arithmetic as ordinary training plus one recomputed forward pass, and
adds disk traffic. It trades speed for capacity.

---

## 2. System overview

```mermaid
flowchart TB
    CLI["sundance CLI<br/>init · import · train · chat · verify · bench"] --> T
    subgraph Engine
        T["Trainer<br/>step loop · optimizer · adapters"] --> S["Stages<br/>embed · blocks · experts · head"]
        S --> C["BlockCache<br/>byte budget · write-back"]
        C --> ST["ShardStore<br/>staging · journal · recovery"]
        ST --> R["Rust core (sundance._core)<br/>file format · commits · read-ahead · scans"]
    end
    D["Data<br/>text · tokens · chat JSONL"] --> T
    R --> F[("Model directory<br/>shards/*.safetensors<br/>sundance.json")]
    T -. backend .-> MLX["MLX<br/>Apple silicon"]
    T -. backend .-> PT["PyTorch<br/>CUDA · MPS · CPU"]
```

| Component | Responsibility | Module |
|---|---|---|
| Rust core | Shard file format (read, write, stream), crash-safe commit and recovery, read-ahead, integrity scan; runs without Python's global lock | `src/` → `sundance._core` |
| ShardStore | Python face of the core: names, staging, statistics; hands tensors to the framework | `store.py`, `pt/store.py` |
| BlockCache | Keeps recently used shards in memory up to a byte budget; writes dirty shards back on eviction or checkpoint | `store.py` |
| Stage | One unit of the model that can run forward and backward on its own | `stages.py`, `pt/engine.py` |
| Trainer | Runs steps, owns the optimizer and adapters, checkpoints | `engine.py`, `pt/engine.py` |
| Data | Turns a step number into micro-batches | `data.py` |
| Bridge | Imports mlx-lm models and Hugging Face PEFT adapters | `bridge.py` (MLX) |

---

## 3. Storage format

A model is a directory:

```
my-model/
├── sundance.json            manifest: format, architecture, config, step, optimizer, adapter config
├── COMMIT.json              journal; exists only while a commit is in progress
├── shards/
│   ├── embed.safetensors
│   ├── block_0000.safetensors
│   ├── block_0000.opt.safetensors           optimizer state for block_0000
│   ├── block_0001.moe.expert_0007.safetensors
│   ├── head.safetensors
│   ├── adapters.safetensors                 low-rank adapters (if any)
│   ├── adapters.opt.safetensors
│   └── <name>.next.safetensors              staged, uncommitted versions
└── source/                  tokenizer and chat template for imported models
```

**Shard contents.** Tensor names are the parameter paths inside the stage's
module (`attn.q.weight`, `mlp.w_in.weight`, `norm1.weight`). Optimizer-state
shards hold `m:<name>` and `v:<name>` (first and second moments, float32),
`__t` (updates this shard has received) and `__g` (the global step of its last
update). The adapters shard holds `<stage>/<module>.lora_a` and `.lora_b`.

**Manifest fields.**

| Field | Meaning |
|---|---|
| `format` | Store format version (1) |
| `arch` | `native` (Sundance's transformer) or `mlx_lm` (imported) |
| `config` | Model configuration |
| `step` | Number of committed optimizer steps |
| `opt` | Optimizer configuration used |
| `lora` | Adapter configuration, if adapters exist |
| `state_id` | Identity of the committed state (used to tell copies apart) |

**Invariant S1.** The committed shards together with `sundance.json` describe
the model exactly as it was after step `step`. Files ending `.next` or `.tmp`
are never part of the committed state.

---

## 4. Block-streamed training

### 4.1 Stages

A model is a sequence of stages $h_1, \dots, h_L$ with parameters
$\theta_1, \dots, \theta_L$, followed by a head that produces the loss:

$$a_0 = x,\qquad a_i = h_i(a_{i-1};\ \theta_i),\qquad \ell = \mathrm{loss}(a_L;\ \theta_{\text{head}},\ y)$$

For Sundance's native transformer the stages are the embedding, each
transformer block (or, in a mixture-of-experts model, each attention half and
each expert layer), and the output head. Each stage is stored in its own shard.

### 4.2 One step

```mermaid
sequenceDiagram
    participant D as Disk
    participant M as Memory
    Note over M: forward
    loop i = 1 … L
        D->>M: load θi
        M->>M: ai = hi(ai-1); keep ai-1
        M-->>D: drop θi
    end
    Note over M: loss at the head → gL = ∂ℓ/∂aL
    Note over M: backward
    loop i = L … 1
        D->>M: load θi and its optimizer state
        M->>M: recompute hi(ai-1); take ∂ℓ/∂θi and gi-1
        M->>M: update θi
        M-->>D: stage new θi and state
    end
    Note over D: commit (section 6)
```

Formally, with $g_i = \partial \ell / \partial a_i$:

$$\frac{\partial \ell}{\partial \theta_i} = \left(\frac{\partial h_i}{\partial \theta_i}\right)^{\!\top} g_i,
\qquad
g_{i-1} = \left(\frac{\partial h_i}{\partial a_{i-1}}\right)^{\!\top} g_i$$

Both are obtained in one vector-Jacobian product: the gradient of the scalar
$\langle h_i(a_{i-1};\theta_i),\ g_i\rangle$ with respect to $(\theta_i, a_{i-1})$.
This is how the code computes them (`backward` in `stages.py`; `autograd.grad`
with `grad_outputs` in `pt/engine.py`).

### 4.3 Correctness

**Claim.** The parameter gradients computed by block streaming equal those of
reverse-mode differentiation of the whole model, and the updates applied equal
those of an optimizer that steps after a full backward pass.

*Argument.* The expressions in §4.2 are the chain rule for the composition
$\mathrm{loss} \circ h_L \circ \dots \circ h_1$, evaluated from the output
backwards, which is exactly what reverse-mode differentiation computes. The
recomputation in the backward pass uses the saved input $a_{i-1}$ and the
not-yet-updated $\theta_i$, so it reproduces the forward values exactly.
Updating $\theta_i$ immediately is safe because, within a step, $\theta_i$ is
used only by stage $i$, and stage $i$ has finished both its forward and
backward use of it before the update. Stages $j < i$ need $g_{i-1}$, which was
computed with the old $\theta_i$. ∎

This is tested numerically against in-memory training on both backends (§15).

### 4.4 Micro-batches

A step may consist of $k$ micro-batches $B_1, \dots, B_k$, possibly spread over
several machines in total $K$. The objective is
$\frac{1}{K}\sum_{j} \ell(B_j)$. Each stage is loaded once per step, processes all of its
micro-batches, sums their gradients, and is updated once:

$$\frac{\partial}{\partial \theta_i}\ \frac{1}{K}\sum_j \ell(B_j) \;=\; \sum_j \frac{1}{K}\ \frac{\partial \ell(B_j)}{\partial \theta_i}$$

Disk traffic is therefore per step, not per micro-batch: $k$ times the tokens
for the same reads and writes.

### 4.5 Compute cost

Ordinary training costs one forward and one backward pass, roughly
$2N + 4N = 6N$ floating-point operations per token for $N$ parameters.
Sundance adds one recomputed forward pass, roughly $8N$ per token, a factor of
about 4/3. (This is the same trade as activation checkpointing.)

---

## 5. Optimizer

### 5.1 AdamW

For a tensor $\theta$ with gradient $g$, learning rate $\eta$, weight decay
$\lambda$, and $t$ the number of updates *this tensor* has received:

$$m \leftarrow \beta_1 m + (1-\beta_1) g,\qquad v \leftarrow \beta_2 v + (1-\beta_2) g^2$$
$$\theta \leftarrow \theta\,(1-\eta\lambda)\;-\;\frac{\eta}{1-\beta_1^{t}}\cdot\frac{m}{\sqrt{v}\big/\sqrt{1-\beta_2^{t}} + \epsilon}$$

This is decoupled weight decay with bias correction, identical to
`torch.optim.AdamW` and to `mlx.optimizers.AdamW(bias_correction=True)`. By
default decay applies only to tensors with two or more dimensions.

The learning rate $\eta$ follows an optional linear warm-up and cosine decay,
evaluated at the global step.

### 5.2 State placement

$m$ and $v$ are stored next to the weights they belong to (`<shard>.opt`), so
memory holds at most one stage's state at a time. When a stage's weights and
state together exceed the cache budget, the MLX backend reads the state lazily
and writes the new weights and state tensor by tensor (`ShardWriter`), so even
a single stage is never held twice.

### 5.3 Shards that miss steps

In a mixture-of-experts model an expert receives no gradient in a step where no
token routes to it. Its counter $t$ stays put (matching what a per-parameter
optimizer does for a parameter with no gradient), and the weight decay it
missed is applied in arrears the next time it is updated:

$$\theta \leftarrow \theta\,(1-\eta\lambda)^{\,\text{gap}},\qquad \text{gap} = (\text{current step} - 1) - \texttt{__g}$$

### 5.4 Gradient clipping

* **Per shard** (default): each stage's gradient is clipped to norm $c$ on its own. Cheap; not equal to whole-model clipping.
* **Global** (exact): a first, read-only backward pass accumulates
  $\lVert g\rVert^2$ over all stages without updating anything; the second pass
  scales every gradient by $\min(1, c/\lVert g\rVert)$. Equal to
  `clip_grad_norm_` over the whole model; costs a second backward pass.

---

## 6. Transactions and crash safety

### 6.1 Protocol

During a step, every updated shard is written to `<name>.next.safetensors`
(through a `.tmp` file and an atomic rename). Commits and recovery are
implemented in the Rust core (`src/txn.rs`). Committing step $s+1$:

```mermaid
stateDiagram-v2
    [*] --> Staging: updates written as .next
    Staging --> Journaled: write COMMIT.json (new manifest + list of names), fsync, atomic rename
    Journaled --> Renamed: rename each .next over its live file
    Renamed --> Committed: write sundance.json atomically
    Committed --> [*]: delete COMMIT.json
```

### 6.2 Recovery

On opening a model directory:

| State found | Meaning | Action |
|---|---|---|
| No journal, stray `.next`/`.tmp` files | Crash before the commit began | Delete them (**roll back** to step $s$) |
| Journal present | Crash during the commit | Rename every listed `.next` that still exists, write the journal's manifest, delete the journal (**roll forward** to step $s+1$) |
| Neither | Clean | Nothing |

**Invariant S2 (atomicity).** After recovery, the directory satisfies S1 for
either step $s$ or step $s+1$, never a mixture.

*Argument.* Before the journal exists, live files and the manifest are untouched,
so deleting staged files restores step $s$. Once the journal exists it records
every name in the transaction and the new manifest; renames are atomic and
idempotent, so replaying them completes step $s+1$ regardless of how many had
happened. The manifest is written atomically, and the journal is deleted only
after it. ∎

In durable mode (`--durable`), each shard file is fsynced before it is renamed,
and the directory itself is fsynced after the renames and after the journal is
removed, so the renames survive a power cut as well as a process crash.

Tested by killing a process in the middle of a step (both backends), by
interrupting a commit half-way (the store, which both backends share), and by
Rust unit tests that build each crash state on disk and recover from it.

### 6.3 Checkpoint interval and in-place mode

`--checkpoint-every K` commits every $K$ steps; between commits, updated shards
stay in the write-back cache where they fit, or are staged. `--inplace` writes
directly over live files: half the disk space, no rollback.

---

## 7. Determinism and resumption

Every data source exposes `get(step, micro)` as a pure function of
(seed, step, micro-batch index). Chat data walks a fresh permutation of the
examples each epoch, the permutation itself a function of (seed, epoch).
Combined with S2, this gives:

**Property R1.** Training $n$ steps, stopping at any point (including a crash),
and resuming produces the same weights as training $n$ steps without stopping.

The training time budget is stored on disk too (`train_time.json`), so a
budget spans interruptions.

---

## 8. Memory model

Let $W_{\max}$ be the size of the largest stage's weights, $W_{\text{opt}}$ its
optimizer state, $A$ the stage inputs saved for the backward pass, and $C$ the
cache budget.

$$\text{peak} \;\approx\; \underbrace{c\cdot (W_{\max} + W_{\text{opt}})}_{\text{working stage}} \;+\; A \;+\; C,
\qquad A = \sum_{i} k\cdot|a_{i-1}|$$

with $k$ micro-batches per step. With streamed writes, measured peak working
memory is about 3.5 × $W_{\max}$ for float32 training from scratch,
independent of depth: a 24-layer, 473 MB model peaked at 73 MB.

$A$ grows with depth × micro-batches × sequence length × width; for very deep
or long-sequence runs it can be kept on disk (MLX: `--activations disk`) or in
host memory (PyTorch: `--activations disk` keeps it on the CPU).

**Chat fine-tuning.** Only positions that count towards the loss pass through
the output layer (§12). For a 262k-word vocabulary this cuts head memory from
gigabytes to megabytes per example.

---

## 9. Disk I/O and wear model

For $P$ bytes of trainable float32 weights, per step and without caching:

| Mode | Disk space | Read per step | Written per step |
|---|---|---|---|
| From scratch, AdamW | $3P$ ($6P$ while a commit is staged) | $4P$ | $3P$ |
| From scratch, SGD | $P$ ($2P$) | $2P$ | $P$ |
| Adapter fine-tuning | base model | $2\times$ base model | adapters only |
| Global clipping | as above | $+P$ | as above |

**Wear.** A drive rated for $E$ terabytes written survives
$E / (3P \cdot \text{steps})$ runs of AdamW training. A 10 GB model writes
30 GB per step; 1,000 steps write 30 TB. Levers: `--accumulate` (more tokens per
write), `--checkpoint-every` with a cache (fewer writes), mixture-of-experts
models (only routed experts are written), and adapter training (no base writes).

**Throughput bound.** A step takes at least
$\max(\text{compute},\ \text{read time} + \text{write time})$. On both backends
the Rust core's read-ahead thread warms the next stage's shards (and, going
backward, their optimizer state) into the page cache while the current stage
computes.

---

## 10. Mixture-of-experts paging

An expert layer computes

$$y = x + \sum_{e \in \text{top-}k(r(\tilde x))} \mathrm{softmax}\big(r(\tilde x)_{\text{top-}k}\big)_e \cdot E_e(\tilde x),\qquad \tilde x = \mathrm{norm}(x)$$

Each expert $E_e$ has its own shard. In a step, the router runs once over all
tokens of all micro-batches; only experts that received at least one token are
read, run, differentiated and written. The backward pass accumulates
$\partial \ell/\partial \tilde x$ and $\partial \ell/\partial(\text{gates})$
from each expert, then differentiates the router and norm once. The routing
decision itself is not differentiated (as in standard top-$k$ routing).

Tested equal to a dense formulation in which every expert runs on every token
and non-selected experts receive zero weight.

---

## 11. Low-rank adapters

A target linear layer $W$ becomes

$$y = Wx + s\cdot B\,(A\,x),\qquad A \in \mathbb{R}^{r\times d_{\text{in}}},\ B\in\mathbb{R}^{d_{\text{out}}\times r}$$

stored as `lora_a` $=A^\top$ and `lora_b` $=B^\top$ (the mlx-lm convention), with
$B$ initialised to zero. The base model is never written; its shards are read
twice per step and may stay cached. Adapters and their optimizer state live in
memory and are committed with each checkpoint. Targets that a given block does
not have (for example `v_proj` in Gemma 4's global-attention layers) are skipped
for that block.

**PEFT import.** A Hugging Face PEFT adapter with rank $r$ and $\alpha$ maps to
$s = \alpha / r$ ($\alpha/\sqrt r$ for rsLoRA). Every tensor is matched to a
block and module and shape-checked before anything is written.

---

## 12. Chat fine-tuning

An example is a conversation ending in an assistant message. Its token sequence is

$$\underbrace{\text{template}(\text{messages}_{<n},\ \text{generation prompt})}_{\text{prompt: not trained}}\ \Vert\ \underbrace{\text{reply} \ \Vert\ \langle\text{end of turn}\rangle}_{\text{trained}}$$

so training sees exactly what `chat` will feed the model at inference. Targets
for prompt positions are marked $-1$. The loss is the mean cross-entropy over
kept positions only, and only kept positions pass through the head, so the cost
of the output layer scales with the reply length, not the prompt length.

---

## 13. Generation

The MLX backend keeps a key/value cache per block (rotating caches for
sliding-window layers). The prompt is processed once; each new token costs one
pass through the model. Between chat turns the caches are kept and only new
tokens are processed, provided the rendered conversation extends what is cached.
Otherwise the caches are rebuilt. The PyTorch backend currently re-runs the
sequence for each token (adequate for spot checks).

---

## 14. Backends

Both backends implement the same contract:

| Contract | MLX | PyTorch |
|---|---|---|
| Shard I/O | reads with `mx.load` (lazy, memory-mapped); whole-shard writes with `mx.save_safetensors`; streamed writes, commits, recovery and read-ahead in the Rust core | all reads, writes, commits, recovery and read-ahead in the Rust core |
| Binding a stage | weights placed into a cached module skeleton | `torch.func.functional_call` on a skeleton on the meta device |
| Gradients | `mx.grad` of $\langle h(a,\theta), g\rangle$ | `torch.autograd.grad(..., grad_outputs=g)` |
| Devices | unified memory (GPU) | one device: CUDA GPU, Apple MPS, or CPU |
| Native models, MoE, LoRA, micro-batches, clipping, masking | yes | yes |
| mlx-lm import, PEFT import, chat, cached generation | yes | not yet |

**Cross-backend property X1.** The native architecture uses the same parameter
names and shapes and the same maths (RMSNorm, non-interleaved rotary embedding,
exact GELU, causal scaled dot-product attention). Optimizer state uses the same
names. A model created or partly trained on one backend continues on the other.
Tested: identical logits within $10^{-4}$, and training split across backends
ends within $10^{-4}$ of training on one.

---

## 15. Verification

Every claim above is checked by comparing Sundance with a straightforward
in-memory implementation that holds the whole model:

| Property | Reference | Tolerance |
|---|---|---|
| Streaming = in-memory (AdamW, SGD) | full model + framework optimizer | $5\times10^{-5}$ on losses and weights |
| Write-back cache, eviction mid-transaction | same | same |
| Micro-batches = one large batch | same, concatenated batch | same |
| Global clipping | `clip_grad_norm_` / `optim.clip_grad_norm` | same |
| Expert paging = dense experts | dense mixture with masked weights | same |
| Adapters | framework LoRA layers trained in memory | same |
| Resume, crash mid-step, crash mid-commit | uninterrupted run | same |
| Imported families | mlx-lm's own model, logit for logit | $3\times10^{-5}$ |
| Cached generation | full recomputation per token | $10^{-4}$ |
| PEFT import | $W + sBA$ computed directly | $10^{-4}$ |
| Cross-backend | the other backend | $10^{-4}$ |
| File format | the reference `safetensors` library, both directions | bit-exact |
| Commits and recovery | crash states built on disk (Rust unit tests) | exact |

`sundance verify` runs the core checks on the user's own machine.

---

## 16. Editions

The Community edition (this repository) runs on **one device**: one Mac, or one
GPU (or the CPU) on Windows and Linux.

Multi-device and multi-machine training (gradient pooling across GPUs or
machines, fault-tolerant membership, elastic scaling) is the **Enterprise
edition**, a separate product under a commercial licence (see `LICENSING.md`).
The Community engine refuses to start as one of several processes (for example
under `torchrun` or MPI) and says how to reach Enterprise. The Community code is
under the Business Source License 1.1: production use is granted on a single
device, and each version converts to Apache 2.0 four years after release.

---

## 17. Limitations

* Speed: no faster than the chip; disk traffic adds time (§9).
* From-scratch training uses float32 weights; half-precision bases are supported for adapter training on MLX.
* Activation memory grows with depth × micro-batches × sequence length (§8).
* The PyTorch backend trains native models; importing third-party architectures is MLX-only for now.
* Per-shard clipping is the default; exact global clipping costs a second backward pass.
