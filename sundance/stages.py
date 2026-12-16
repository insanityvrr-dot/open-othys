"""Stages: the units a model is streamed through.

A stage owns one or more shards and knows how to run forward and backward
through them while holding only its own weights in memory.

Every method takes a *list* of micro-batches. The stage's weights are loaded
once, all micro-batches pass through, gradients are summed, and one update is
applied. Disk traffic is therefore per step, not per micro-batch.

Backward takes each micro-batch's stage input and the gradient of the loss with
respect to the stage output (the cotangent), and returns the gradients with
respect to the stage inputs.
"""

from __future__ import annotations

import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

F32 = mx.float32


def flat(tree) -> dict:
    return dict(tree_flatten(tree))


def _dot(y, cot):
    return (y.astype(F32) * cot.astype(F32)).sum()


def _eval(*xs):
    mx.eval([x for x in xs if x is not None])


def _add(acc, g):
    return g if acc is None else tree_map(lambda a, b: a + b, acc, g)


class Stage:
    name: str
    adaptable = False          # may carry LoRA adapters
    takes_tokens = False
    clusterable = True         # gradients can be pooled across devices (multi-device editions)

    def shard_names(self, store) -> list[str]:
        return [self.name]

    def prefetch_names(self) -> list[str]:
        return [self.name]


class DenseStage(Stage):
    """A stage backed by a single module stored in a single shard."""

    def __init__(self, name, factory, skel_key, call=None, takes_tokens=False,
                 adaptable=False, lora_default=(), decode_call=None, new_cache=None):
        self.name = name
        self.factory = factory
        self.skel_key = skel_key
        self.call = call or (lambda m, x: m(x))
        self.decode_call = decode_call
        self.new_cache = new_cache
        self.takes_tokens = takes_tokens
        self.adaptable = adaptable
        self.lora_default = tuple(lora_default)

    def init(self, store) -> None:
        m = self.factory(None)
        p = flat(m.parameters())
        mx.eval(list(p.values()))
        store.save_direct(self.name, p)

    def _bind(self, tr):
        return tr.bind(self.name, self.skel_key, self.factory, tr.lora_paths.get(self.name, ()))

    def forward(self, tr, xs: list) -> list:
        if not xs:
            return []
        m = self._bind(tr)
        ys = []
        for x in xs:
            y = self.call(m, x)
            mx.eval(y)
            ys.append(y)
        tr.release(self.name, m)
        return ys

    def decode(self, tr, x, cache):
        """Forward for generation, reusing this block's key/value cache."""
        m = self._bind(tr)
        y = self.decode_call(m, x, cache) if (cache is not None and self.decode_call) else self.call(m, x)
        mx.eval(y)
        tr.release(self.name, m)
        return y

    def backward(self, tr, xs: list, cots: list, need_input_grad=True) -> list:
        m = self._bind(tr)
        call = self.call
        params = m.trainable_parameters()
        has_p = len(tree_flatten(params)) > 0
        want_h = need_input_grad and not self.takes_tokens
        acc = None
        ghs = []
        for x, cot in zip(xs, cots):
            gp = gh = None
            if has_p and want_h:
                def s(p, h):
                    m.update(p)
                    return _dot(call(m, h), cot)
                gp, gh = mx.grad(s, argnums=(0, 1))(params, x)
            elif has_p:
                def s(p):
                    m.update(p)
                    return _dot(call(m, x), cot)
                gp = mx.grad(s)(params)
            elif want_h:
                gh = mx.grad(lambda h: _dot(call(m, h), cot))(x)
            if gp is not None:
                acc = _add(acc, gp)
            _eval(acc, gh)
            del gp
            ghs.append(gh)
        if has_p:
            m.update(params)
            g = flat(acc) if acc is not None else {}
            acc = params = None
            tr.apply(self.name, m, g)
        tr.release(self.name, m)
        return ghs


class HeadStage(DenseStage):
    """Final stage: maps hidden states to logits and computes the loss."""

    def logits(self, tr, x):
        return self.forward(tr, [x])[0]

    def loss(self, tr, xs: list, targets: list, train: bool, scale: float = 1.0):
        """Returns ``(losses, input_grads)``. With ``train`` the head is updated
        with the gradient of ``scale * sum(mean loss of each micro-batch)``."""
        m = self._bind(tr)
        call = self.call
        params = m.trainable_parameters() if train else None
        has_p = train and len(tree_flatten(params)) > 0
        acc = None
        losses, ghs = [], []
        for x, y in zip(xs, targets):
            y_np = np.array(y)
            sel = None
            if (y_np < 0).any():
                # Targets below zero are ignored (the prompt, in chat fine-tuning). Only the
                # kept positions go through the output layer: with a 262k-word vocabulary,
                # scoring every prompt position would cost gigabytes for nothing.
                b_idx, t_idx = np.nonzero(y_np >= 0)
                sel = (mx.array(b_idx.astype(np.int32)), mx.array(t_idx.astype(np.int32)))
                y = mx.array(y_np[b_idx, t_idx])

            def ce(h, y=y, sel=sel):
                if sel is not None:
                    h = h[sel[0], sel[1]][None]
                    lg = call(m, h).astype(F32)[0]
                else:
                    lg = call(m, h).astype(F32)
                return nn.losses.cross_entropy(lg, y, reduction="mean") * scale

            gh = None
            if not train:
                loss = ce(x)
            elif has_p:
                def f(p, h):
                    m.update(p)
                    return ce(h)
                loss, (gp, gh) = mx.value_and_grad(f, argnums=(0, 1))(params, x)
                acc = _add(acc, gp)
                del gp
            else:
                loss, gh = mx.value_and_grad(ce)(x)
            _eval(loss, acc, gh)
            losses.append(float(loss.item()) / scale)
            ghs.append(gh)
        if has_p:
            m.update(params)
            g = flat(acc) if acc is not None else {}
            acc = params = None
            tr.apply(self.name, m, g)
        tr.release(self.name, m)
        return losses, ghs


class MoEStage(Stage):
    """Residual mixture-of-experts feed-forward layer with per-expert shards.

    Only the experts that tokens in the current step route to are read from
    disk, and only those are updated and written back.

        out = x + sum_e gate_e * expert_e(norm(x))   over each token's top-k experts

    The layer acts on each token independently, so micro-batches are simply
    concatenated and each routed expert is loaded once per step.
    """

    clusterable = False

    def __init__(self, name, core_factory, expert_factory, n_experts, top_k, skel_prefix="moe"):
        self.name = name
        self.core_factory = core_factory
        self.expert_factory = expert_factory
        self.n_experts = n_experts
        self.top_k = top_k
        self.skel_prefix = skel_prefix

    def expert_name(self, e: int) -> str:
        return f"{self.name}.expert_{int(e):04d}"

    def shard_names(self, store):
        return [self.name] + [self.expert_name(e) for e in range(self.n_experts)]

    def init(self, store) -> None:
        m = self.core_factory(None)
        p = flat(m.parameters())
        mx.eval(list(p.values()))
        store.save_direct(self.name, p)
        for e in range(self.n_experts):
            m = self.expert_factory(None)
            p = flat(m.parameters())
            mx.eval(list(p.values()))
            store.save_direct(self.expert_name(e), p)

    def _core(self, tr):
        return tr.bind(self.name, self.skel_prefix + "_core", self.core_factory, ())

    def _expert(self, tr, e):
        return tr.bind(self.expert_name(e), self.skel_prefix + "_expert", self.expert_factory, ())

    def _route(self, core, x2):
        xn = core.norm(x2)
        logits = core.router(xn)
        k = self.top_k
        idx = mx.argpartition(-logits, kth=k - 1, axis=-1)[:, :k]
        gates = mx.softmax(mx.take_along_axis(logits, idx, axis=-1).astype(F32), axis=-1)
        mx.eval(xn, idx, gates)
        return xn, idx, gates

    @staticmethod
    def _groups(idx):
        idx_np = np.array(idx)
        for e in np.unique(idx_np):
            t, s = np.nonzero(idx_np == e)
            yield int(e), mx.array(t.astype(np.int32)), mx.array(s.astype(np.int32))

    @staticmethod
    def _join(xs):
        d = xs[0].shape[-1]
        parts = [x.reshape(-1, d) for x in xs]
        return (parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)), [p.shape[0] for p in parts]

    @staticmethod
    def _split(y2, sizes, like):
        out, o = [], 0
        for n, x in zip(sizes, like):
            out.append(y2[o:o + n].reshape(x.shape))
            o += n
        mx.eval(out)
        return out

    new_cache = None

    def decode(self, tr, x, cache):
        return self.forward(tr, [x])[0]

    def forward(self, tr, xs: list) -> list:
        x2, sizes = self._join(xs)
        core = self._core(tr)
        xn, idx, gates = self._route(core, x2)
        tr.release(self.name, core)
        out = mx.zeros_like(x2)
        used = 0
        for e, ti, si in self._groups(idx):
            ex = self._expert(tr, e)
            y = ex(xn[ti]) * gates[ti, si][:, None].astype(x2.dtype)
            out = out.at[ti].add(y)
            mx.eval(out)
            tr.release(self.expert_name(e), ex)
            used += 1
        tr.note_experts(used, self.n_experts)
        return self._split(x2 + out, sizes, xs)

    def backward(self, tr, xs: list, cots: list, need_input_grad=True) -> list:
        x2, sizes = self._join(xs)
        cot2, _ = self._join(cots)
        core = self._core(tr)
        xn, idx, gates = self._route(core, x2)
        g_xn = mx.zeros(xn.shape, dtype=F32)
        g_gates = mx.zeros(gates.shape, dtype=F32)
        for e, ti, si in self._groups(idx):
            ex = self._expert(tr, e)
            xs_e, gs, cs = xn[ti], gates[ti, si], cot2[ti]
            params = ex.trainable_parameters()
            has_p = len(tree_flatten(params)) > 0
            if has_p:
                def s(p, a, g):
                    ex.update(p)
                    return _dot(ex(a) * g[:, None].astype(a.dtype), cs)
                gp, gx, gg = mx.grad(s, argnums=(0, 1, 2))(params, xs_e, gs)
            else:
                gp = None
                gx, gg = mx.grad(lambda a, g: _dot(ex(a) * g[:, None].astype(a.dtype), cs),
                                 argnums=(0, 1))(xs_e, gs)
            g_xn = g_xn.at[ti].add(gx.astype(F32))
            g_gates = g_gates.at[ti, si].add(gg.astype(F32))
            _eval(gp, g_xn, g_gates)
            if has_p:
                ex.update(params)
                g, gp, params = flat(gp), None, None
                tr.apply(self.expert_name(e), ex, g)
            tr.release(self.expert_name(e), ex)

        params = core.trainable_parameters()
        has_p = len(tree_flatten(params)) > 0

        def sc_inner(h):
            xn_ = core.norm(h)
            lg = core.router(xn_)
            gt = mx.softmax(mx.take_along_axis(lg, idx, axis=-1).astype(F32), axis=-1)
            return (xn_.astype(F32) * g_xn).sum() + (gt * g_gates).sum() + _dot(h, cot2)

        gp = gh = None
        if has_p:
            def sc(p, h):
                core.update(p)
                return sc_inner(h)
            if need_input_grad:
                gp, gh = mx.grad(sc, argnums=(0, 1))(params, x2)
            else:
                gp = mx.grad(lambda p: sc(p, x2))(params)
        elif need_input_grad:
            gh = mx.grad(sc_inner)(x2)
        _eval(gp, gh)
        if has_p:
            core.update(params)
            g, gp, params = flat(gp), None, None
            tr.apply(self.name, core, g)
        tr.release(self.name, core)
        if gh is None:
            return [None] * len(xs)
        return self._split(gh, sizes, xs)
