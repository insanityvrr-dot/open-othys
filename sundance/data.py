"""Datasets. Every batch is a pure function of (seed, step, micro-batch), so a
resumed run, or a step that was redone after a failure, sees exactly the
batches an uninterrupted run would have seen."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _rng(seed: int, step: int, sub: int = 0) -> np.random.Generator:
    key = [int(seed), int(step)] + ([int(sub)] if sub else [])
    return np.random.default_rng(key)


class TokenData:
    """Random windows over a flat array of token ids."""

    def __init__(self, tokens: np.ndarray, seq: int, batch: int, seed: int = 0):
        if len(tokens) < seq + 2:
            raise ValueError("Dataset is shorter than one sequence")
        self.tokens, self.seq, self.batch, self.seed = tokens, seq, batch, seed

    def get(self, step: int, sub: int = 0):
        """Batch for ``step``; ``sub`` selects the micro-batch within the step."""
        r = _rng(self.seed, step, sub)
        starts = r.integers(0, len(self.tokens) - self.seq - 1, size=self.batch)
        idx = starts[:, None] + np.arange(self.seq + 1)[None, :]
        chunk = np.asarray(self.tokens[idx], dtype=np.int32)
        return chunk[:, :-1], chunk[:, 1:]


def byte_text(path, seq: int, batch: int, seed: int = 0) -> TokenData:
    """Byte-level data from any file (vocabulary of 256, no tokenizer needed)."""
    return TokenData(np.memmap(Path(path), dtype=np.uint8, mode="r"), seq, batch, seed)


def token_bin(path, seq: int, batch: int, dtype: str = "uint16", seed: int = 0) -> TokenData:
    """Pre-tokenized data stored as a flat binary file of token ids."""
    return TokenData(np.memmap(Path(path), dtype=dtype, mode="r"), seq, batch, seed)


class MarkovData:
    """Synthetic but learnable data: each token is followed by one of four fixed
    successors with probabilities 0.7/0.1/0.1/0.1. A model that learns the table
    reaches a loss near ``floor`` (the entropy), far below ln(vocab)."""

    PROBS = np.array([0.7, 0.1, 0.1, 0.1])

    def __init__(self, vocab: int, seq: int, batch: int, seed: int = 0):
        self.vocab, self.seq, self.batch, self.seed = vocab, seq, batch, seed
        table_rng = np.random.default_rng(seed + 7919)
        self.succ = np.stack([table_rng.permutation(vocab)[:4] for _ in range(vocab)])
        self.floor = float(-(self.PROBS * np.log(self.PROBS)).sum())

    def get(self, step: int, sub: int = 0):
        r = _rng(self.seed, step, sub)
        out = np.empty((self.batch, self.seq + 1), dtype=np.int32)
        out[:, 0] = r.integers(0, self.vocab, size=self.batch)
        choice = r.choice(4, size=(self.batch, self.seq), p=self.PROBS)
        for t in range(self.seq):
            out[:, t + 1] = self.succ[out[:, t], choice[:, t]]
        return out[:, :-1], out[:, 1:]


def tokenized_text(tokenizer_json, text_path, seq: int, batch: int, seed: int = 0,
                   cache_dir=None) -> TokenData:
    """Tokenize a text file with a Hugging Face ``tokenizer.json`` (cached on disk)."""
    import hashlib

    from tokenizers import Tokenizer

    text_path = Path(text_path)
    st = text_path.stat()
    tag = hashlib.sha1(f"{text_path.resolve()}:{st.st_size}:{st.st_mtime_ns}:{tokenizer_json}".encode())
    cache = Path(cache_dir or text_path.parent) / f".{text_path.name}.{tag.hexdigest()[:10]}.tokens.u32"
    if not cache.exists():
        tok = Tokenizer.from_file(str(tokenizer_json))
        with open(text_path, encoding="utf-8", errors="replace") as f, open(cache, "wb") as out:
            while True:
                lines = f.readlines(4 << 20)
                if not lines:
                    break
                for enc in tok.encode_batch(lines, add_special_tokens=False):
                    np.asarray(enc.ids, dtype=np.uint32).tofile(out)
    return TokenData(np.memmap(cache, dtype=np.uint32, mode="r"), seq, batch, seed)


class ChatData:
    """Chat fine-tuning data: a JSONL file of ``{"messages": [...]}`` conversations.

    Each example is rendered with the model's own chat template. The prompt is
    the conversation up to the last assistant turn plus the template's
    generation prompt (exactly what ``sundance chat`` feeds the model); the
    target is the last assistant message followed by the end-of-turn token.
    Only the target tokens count towards the loss.

    ``get(step, sub)`` walks the data in a fresh shuffle each epoch, one example
    per micro-batch, and is a pure function of its arguments, so resumed runs
    see exactly the same examples.
    """

    END_TOKENS = ("<turn|>", "<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<|end|>")

    def __init__(self, path, tokenizer_dir, accumulate: int = 1, seed: int = 0, max_len: int = 4096,
                 limit: int | None = None, log=print):
        import json
        import os
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        vocab = self.tok.get_vocab()
        end = next((vocab[t] for t in self.END_TOKENS if t in vocab), None)
        if end is None:
            eos = self.tok.eos_token_id
            end = eos[0] if isinstance(eos, (list, tuple)) else eos
        self.end = end
        self.accumulate, self.seed = max(1, accumulate), seed
        self.examples, skipped = [], 0
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                msgs = json.loads(line)["messages"]
                if msgs[-1]["role"] != "assistant":
                    raise ValueError("every example must end with an assistant message")
                ids, n_prompt = self._encode(msgs)
                if len(ids) > max_len:
                    skipped += 1
                    continue
                self.examples.append((ids, n_prompt))
                if limit and len(self.examples) >= limit:
                    break
        if not self.examples:
            raise ValueError(f"no usable examples in {path}")
        lens = sorted(len(e[0]) for e in self.examples)
        self.tokens = sum(lens)
        self.target_tokens = sum(len(e[0]) - e[1] for e in self.examples)
        if log:
            log(f"{path}: {len(self.examples)} examples, {self.tokens:,} tokens "
                f"({self.target_tokens:,} trained on), median length {lens[len(lens) // 2]}"
                + (f", {skipped} longer than {max_len} skipped" if skipped else ""))

    def _render(self, msgs, gen):
        kw = {"tokenize": True, "add_generation_prompt": gen}
        try:
            out = self.tok.apply_chat_template(msgs, enable_thinking=False, **kw)
        except TypeError:
            out = self.tok.apply_chat_template(msgs, **kw)
        if hasattr(out, "keys"):
            out = out["input_ids"]
        if out and isinstance(out[0], list):
            out = out[0]
        return list(out)

    def _encode(self, msgs):
        prompt = self._render(msgs[:-1], gen=True)
        answer = self.tok.encode(msgs[-1]["content"], add_special_tokens=False)
        return prompt + answer + [self.end], len(prompt)

    def __len__(self):
        return len(self.examples)

    def example(self, i: int):
        ids, n_prompt = self.examples[i]
        x = np.asarray(ids[:-1], dtype=np.int32)[None]
        y = np.asarray(ids[1:], dtype=np.int32).copy()
        y[: n_prompt - 1] = -1                       # predict only the reply and its end token
        return x, y[None]

    def get(self, step: int, sub: int = 0):
        n = len(self.examples)
        g = step * self.accumulate + sub
        epoch, pos = divmod(g, n)
        order = np.random.default_rng([self.seed, 7, epoch]).permutation(n)
        return self.example(int(order[pos]))

    def steps_per_epoch(self) -> int:
        return -(-len(self.examples) // self.accumulate)
