"""``sundance chat``: talk to an imported model from the terminal.

The model is streamed through Sundance exactly as in training. By default as
much of it as fits in 60% of RAM stays in memory, so a model that fits answers
at full speed, and one that does not still runs, more slowly, from the SSD.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

GB = 1 << 30
DIM, BOLD, RESET = "\033[2m", "\033[1m", "\033[0m"

HELP = """Commands:
  /system TEXT   replace the system prompt (/system alone shows it, /system off removes it)
  /reset         forget the conversation (keeps the system prompt)
  /think on|off  let the model reason before answering (Gemma 4 and similar)
  /temp X        sampling temperature (0 = always pick the most likely token)
  /max N         most tokens per answer
  /save FILE     write the conversation to a file
  /quit          leave (or Ctrl-D)
Start a message with \"\"\" to type several lines; end it with \"\"\" on its own line.
Ctrl-C while the model is answering stops the answer."""


def _ram() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 16 * GB


class Session:
    """Keeps every block's key/value cache between turns, so a follow-up message
    only processes the new tokens."""

    def __init__(self, trainer):
        self.tr = trainer
        self.reset()

    def reset(self) -> None:
        self.caches = [st.new_cache() if getattr(st, "new_cache", None) else None
                       for st in self.tr.stages[:-1]]
        self.ids: list[int] = []

    def feed(self, new_ids: list[int]):
        h = mx.array([new_ids])
        for st, c in zip(self.tr.stages[:-1], self.caches):
            h = st.decode(self.tr, h, c)
        logits = self.tr.head.logits(self.tr, h[:, -1:])[0, -1].astype(mx.float32)
        self.ids += list(new_ids)
        return logits

    def prepare(self, full_ids: list[int]):
        """Bring the caches up to ``full_ids`` and return the next-token logits."""
        n = len(self.ids)
        if n == 0 or n >= len(full_ids) or full_ids[:n] != self.ids:
            self.reset()
            n = 0
        return self.feed(full_ids[n:])


class Chat:
    def __init__(self, root, cache_gb=None, adapters: bool = True, temperature: float = 0.0,
                 top_p: float = 1.0, max_tokens: int = 768, system: str | None = None,
                 think: bool = False, seed: int = 0, out=sys.stdout, latest: bool = False):
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
        from transformers import AutoTokenizer

        from .engine import Trainer
        from .store import ShardStore

        self.root = Path(root)
        store = ShardStore(self.root)
        man = store.manifest
        if man.get("arch") != "mlx_lm" or not (self.root / "source" / "tokenizer.json").exists():
            raise SystemExit("chat needs a model imported with `sundance import` (it needs the tokenizer)")
        names = store.names()
        weights = sum(store.size(n) for n in names if not n.endswith(".opt") and not n.startswith("adapters"))
        if cache_gb is None:
            cache_gb = min(weights * 1.05, 0.6 * _ram()) / GB
        self.use_adapters = adapters and bool(man.get("lora")) and store.exists("adapters")
        self.tr = Trainer(self.root, mode="lora" if self.use_adapters else "full", cache_gb=cache_gb)
        self.adapter_note = ""
        if self.use_adapters and not latest and store.exists("adapters.best"):
            self.tr.adapters = dict(store.load("adapters.best"))
            self.adapter_note = " (best-scoring checkpoint)"
        self.weights_gb = weights / GB
        self.cache_gb = cache_gb
        self.tok = AutoTokenizer.from_pretrained(str(self.root / "source"))
        self.stop = self._stop_ids()
        vocab = self.tok.get_vocab()
        self.ch_open = vocab.get("<|channel>")
        self.ch_close = vocab.get("<channel|>")
        if system is None:
            p = self.root / "source" / "system_prompt.txt"
            system = p.read_text().strip() if p.exists() else None
        self.system = system
        self.temperature, self.top_p, self.max_tokens, self.think = temperature, top_p, max_tokens, think
        self.rng = np.random.default_rng(seed)
        self.messages: list[dict] = []
        self.session = Session(self.tr)
        self.out = out

    def _stop_ids(self) -> set:
        ids = set()
        eos = self.tok.eos_token_id
        if eos is not None:
            ids |= set(eos) if isinstance(eos, (list, tuple)) else {eos}
        gc = self.root / "source" / "generation_config.json"
        if gc.exists():
            e = json.loads(gc.read_text()).get("eos_token_id")
            if e is not None:
                ids |= set(e) if isinstance(e, list) else {e}
        vocab = self.tok.get_vocab()
        for t in ("<turn|>", "<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<|end|>"):
            if t in vocab:
                ids.add(vocab[t])
        return ids

    # ---- prompt ------------------------------------------------------------
    def _render(self) -> list[int]:
        msgs = ([{"role": "system", "content": self.system}] if self.system else []) + self.messages
        kw = {"add_generation_prompt": True, "tokenize": True}
        try:
            out = self.tok.apply_chat_template(msgs, enable_thinking=self.think, **kw)
        except Exception:
            if not self.system:
                raise
            # Some templates have no system role: fold it into the first user turn.
            first = dict(msgs[1])
            first["content"] = f"{self.system}\n\n{first['content']}"
            out = self.tok.apply_chat_template([first] + msgs[2:], enable_thinking=self.think, **kw)
        if hasattr(out, "keys"):
            out = out["input_ids"]
        if out and isinstance(out[0], list):
            out = out[0]
        return list(out)

    def _sample(self, logits) -> int:
        if self.temperature <= 0:
            return int(mx.argmax(logits).item())
        p = np.array(mx.softmax(logits / self.temperature), dtype=np.float64)
        if self.top_p < 1.0:
            order = np.argsort(-p)
            keep = order[: int(np.searchsorted(np.cumsum(p[order]), self.top_p)) + 1]
            mask = np.zeros_like(p)
            mask[keep] = p[keep]
            p = mask
        return int(self.rng.choice(len(p), p=p / p.sum()))

    # ---- one answer ----------------------------------------------------------
    def ask(self, text: str, stream: bool = True) -> dict:
        self.messages.append({"role": "user", "content": text})
        ids = self._render()
        t0 = time.perf_counter()
        logits = self.session.prepare(ids)
        t_first = None
        answer, thought = [], []
        shown, in_thought, interrupted = "", False, False
        stopped = False
        try:
            for _ in range(self.max_tokens):
                nxt = self._sample(logits)
                if t_first is None:
                    t_first = time.perf_counter() - t0
                if nxt in self.stop:
                    stopped = True
                    break
                if nxt == self.ch_open:
                    in_thought = True
                    if stream:
                        self.out.write(f"{DIM}(thinking) ")
                elif nxt == self.ch_close:
                    in_thought = False
                    if stream:
                        self.out.write(f"{RESET}\n")
                elif in_thought:
                    thought.append(nxt)
                else:
                    answer.append(nxt)
                    if stream:
                        txt = self.tok.decode(answer, skip_special_tokens=True)
                        if not txt.endswith("�"):
                            self.out.write(txt[len(shown):])
                            self.out.flush()
                            shown = txt
                logits = self.session.feed([nxt])
        except KeyboardInterrupt:
            interrupted = True
        elapsed = time.perf_counter() - t0
        reply = self.tok.decode(answer, skip_special_tokens=True).strip()
        if stream:
            self.out.write(reply[len(shown.strip()):] if reply.startswith(shown.strip()) else "")
            self.out.write(RESET + "\n")
        self.messages.append({"role": "assistant", "content": reply})
        n = len(answer) + len(thought)
        gen_time = max(elapsed - (t_first or 0), 1e-9)
        return {"reply": reply, "tokens": n, "prompt_tokens": len(ids), "first_token_s": t_first or elapsed,
                "tokens_per_s": (n - 1) / gen_time if n > 1 else 0.0, "stopped": stopped,
                "interrupted": interrupted}

    # ---- REPL ----------------------------------------------------------------
    def banner(self) -> str:
        where = ("fully in memory" if self.cache_gb >= self.weights_gb
                 else f"{self.cache_gb:.1f} GB in memory, the rest streamed from the SSD")
        name = self.root.name
        lines = [f"{BOLD}Sundance chat{RESET}  {name}  ({self.weights_gb:.1f} GB, {where})"]
        if self.use_adapters:
            src = self.tr.store.manifest.get("lora_source", {}).get("path", "trained adapters")
            lines.append(f"Adapter: {Path(src).name if '/' in str(src) else src}{self.adapter_note}")
        lines.append(f"System prompt: {'yes' if self.system else 'none'}.  /help for commands, /quit to leave.")
        return "\n".join(lines)

    def command(self, line: str) -> bool:
        """Handle a /command. Returns False to quit."""
        cmd, _, arg = line[1:].partition(" ")
        arg = arg.strip()
        if cmd in ("quit", "exit", "q"):
            return False
        if cmd == "help":
            print(HELP)
        elif cmd == "reset":
            self.messages.clear()
            self.session.reset()
            print("Conversation cleared.")
        elif cmd == "system":
            if not arg:
                print(self.system or "(no system prompt)")
            else:
                self.system = None if arg == "off" else arg
                self.messages.clear()
                self.session.reset()
                print("System prompt " + ("removed" if self.system is None else "set") + "; conversation cleared.")
        elif cmd == "think":
            self.think = arg != "off"
            print(f"Thinking {'on' if self.think else 'off'}.")
        elif cmd == "temp":
            self.temperature = float(arg)
            print(f"Temperature {self.temperature}.")
        elif cmd == "max":
            self.max_tokens = int(arg)
            print(f"Up to {self.max_tokens} tokens per answer.")
        elif cmd == "save":
            path = Path(arg or "chat.md").expanduser()
            with open(path, "w") as f:
                if self.system:
                    f.write(f"## system\n\n{self.system}\n\n")
                for m in self.messages:
                    f.write(f"## {m['role']}\n\n{m['content']}\n\n")
            print(f"Saved to {path}")
        else:
            print(f"Unknown command /{cmd}. /help lists them.")
        return True

    def repl(self) -> None:
        print(self.banner())
        while True:
            try:
                line = input(f"\n{BOLD}you>{RESET} ")
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if line.strip().startswith('"""'):
                parts = [line.strip()[3:]]
                while True:
                    try:
                        nxt = input("... ")
                    except EOFError:
                        break
                    if nxt.strip() == '"""':
                        break
                    parts.append(nxt)
                line = "\n".join(parts)
            line = line.strip()
            if not line:
                continue
            if line.startswith("/"):
                if not self.command(line):
                    return
                continue
            sys.stdout.write(f"\n{BOLD}model>{RESET} ")
            sys.stdout.flush()
            r = self.ask(line)
            note = " (stopped)" if r["interrupted"] else (" (hit /max)" if not r["stopped"] else "")
            print(f"{DIM}[{r['tokens']} tokens, {r['tokens_per_s']:.1f} tok/s, "
                  f"first token {r['first_token_s']:.1f}s]{note}{RESET}")


def run(a) -> None:
    system = None
    if a.system_file:
        system = Path(a.system_file).expanduser().read_text().strip()
    elif a.system is not None:
        system = a.system or None
    chat = Chat(a.dir, cache_gb=a.cache_gb, adapters=not a.no_adapter, temperature=a.temperature,
                top_p=a.top_p, max_tokens=a.max_tokens, system=system, think=a.think, seed=a.seed,
                latest=a.latest)
    if a.prompt:
        r = chat.ask(a.prompt, stream=True)
        print(f"{DIM}[{r['tokens']} tokens, {r['tokens_per_s']:.1f} tok/s, "
              f"first token {r['first_token_s']:.1f}s]{RESET}", file=sys.stderr)
        return
    chat.repl()
