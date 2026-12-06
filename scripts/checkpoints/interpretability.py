"""Checkpoints for :mod:`generativeaikit.interpretability`: the small trained models it dissects.

Every model is stored with :func:`generativeaikit.interpretability.utils.checkpoints.pack` and
rebuilt with
:func:`~generativeaikit.interpretability.utils.checkpoints.unpack`. A few minutes on an M4.

Slugs
-----
``induction``
    A 2-layer attention-only transformer on random tokens ending in a repeated block of
    4 to 12 tokens (Elhage 2021, Olsson 2022), under ``model``. The varying period rules
    out a positional shortcut, so it learns previous-token and induction heads.
``ioi``
    A 2-layer transformer trained on indirect-object prompts (Wang 2022), under ``model``.
``othello``
    A 3-layer transformer trained on next legal moves of Othello-like games (Li 2023),
    under ``model``: probes, the logit and tuned lens, SAEs.
``grokking``
    A :class:`~generativeaikit.interpretability.ModularMLP` on addition mod 31 under ``model``,
    with the logged curves and progress measures of its run (Nanda 2023).
``superposition``
    Toy models ``s0 .. s4`` of 5 features in 2 dimensions at the sparsities in
    ``sparsity``, and ``wide``: 20 features in 5 dimensions at sparsity 0.9 (Elhage 2022).
``image``
    A ReLU MLP ``192 -> 32 -> 4`` classifying the shape of 8x8 shape images, under
    ``model`` (saliency, occlusion, LIME, SHAP, IG, TCAV).
``facts``
    A 2-layer transformer that recalls ``facts()`` under ``model`` (causal tracing,
    ROME), and one transcoder per MLP under ``tc0``, ``tc1`` (attribution graphs).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    HookedTransformer,
    facts,
    ioi_prompts,
    othello_task,
    run_with_cache,
    shape_images,
    train_dictionary,
    train_grokking,
    train_toy_model,
)
from generativeaikit.interpretability.utils.checkpoints import pack

Arrays = dict[str, np.ndarray]
SPARSITIES = (0.0, 0.7, 0.9, 0.97, 0.99)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _adam(model: nn.Module, loss: Callable[[int], nn.Tensor], steps: int, lr: float) -> float:
    opt = nn.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    value = 0.0
    for step in range(steps):
        opt.lr = lr * min(1.0, (step + 1) / 100) * (1.0 - 0.9 * step / steps)
        out = loss(step)
        opt.zero_grad()
        out.backward()
        opt.step()
        value = out.item()
    return value


def _lm_loss(model: HookedTransformer, x: np.ndarray, y: np.ndarray) -> nn.Tensor:
    logits = model(x)
    return nn.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-1)


def _repeats(rng: np.random.Generator, n: int = 64, length: int = 24) -> tuple[Any, Any]:
    x = rng.integers(0, 16, (n, length))
    y = np.full((n, length), -1)
    for i, half in enumerate(rng.integers(4, 13, n)):
        start = length - 2 * half
        x[i, start + half :] = x[i, start : start + half]
        y[i, start + half - 1 : -1] = x[i, start + half :]
    return x, y


def _induction(seed: int) -> Arrays:
    model = HookedTransformer(16, 32, 2, 4, 24, seed=seed, mlp=False, norm=False)
    rng = np.random.default_rng(seed)

    def loss(step: int) -> nn.Tensor:
        return _lm_loss(model, *_repeats(rng))

    _log(f"induction: final loss {_adam(model, loss, 3000, 1e-2):.3f}")
    return pack(model, "model")


def _ioi(seed: int) -> Arrays:
    model = HookedTransformer(18, 32, 2, 4, 14, seed=seed)

    def loss(step: int) -> nn.Tensor:
        p = ioi_prompts(64, seed=seed * 1000 + step)
        return nn.cross_entropy(model(p.tokens)[:, -1], p.io)

    _log(f"ioi: final loss {_adam(model, loss, 1500, 5e-3):.3f}")
    return pack(model, "model")


def _othello(seed: int) -> Arrays:
    task = othello_task(3000, seed=seed)
    model = HookedTransformer(task.pad + 1, 32, 3, 4, 31, seed=seed)
    rng = np.random.default_rng(seed)

    def loss(step: int) -> nn.Tensor:
        idx = rng.integers(0, len(task.inputs), 64)
        return _lm_loss(model, task.inputs[idx], task.targets[idx])

    _log(f"othello: final loss {_adam(model, loss, 3000, 3e-3):.3f}")
    return pack(model, "model")


def _grokking(seed: int) -> Arrays:
    run = train_grokking(steps=3000, log_every=50, seed=seed)
    _log(f"grokking: final test accuracy {run.test_accuracy[-1]:.3f}")
    out = pack(run.model, "model")
    for field in (
        "steps",
        "train_loss",
        "test_loss",
        "train_accuracy",
        "test_accuracy",
        "restricted_loss",
        "excluded_loss",
        "frequency_norms",
        "key_frequencies",
    ):
        value = getattr(run, field)
        out[field] = value if value.dtype.kind == "i" else value.astype(np.float32)
    return out


def _superposition(seed: int) -> Arrays:
    out: Arrays = {"sparsity": np.array(SPARSITIES)}
    for i, s in enumerate(SPARSITIES):
        out |= pack(train_toy_model(5, 2, s, importance_decay=1.0, steps=3000, seed=seed), f"s{i}")
    out |= pack(train_toy_model(20, 5, 0.9, importance_decay=0.9, steps=4000, seed=seed), "wide")
    _log("superposition: 6 toy models")
    return out


def _image(seed: int) -> Arrays:
    x, shape, _ = shape_images(4000, seed=seed)
    model = nn.MLP([192, 32, 4], activation="relu", rng=seed)
    rng = np.random.default_rng(seed)

    def loss(step: int) -> nn.Tensor:
        idx = rng.integers(0, len(x), 128)
        return nn.cross_entropy(model(nn.Tensor(x[idx])), shape[idx])

    _log(f"image: final loss {_adam(model, loss, 2000, 3e-3):.3f}")
    xt, st, _ = shape_images(500, seed=seed + 1)
    with nn.no_grad():
        acc = float((model(nn.Tensor(xt)).data.argmax(1) == st).mean())
    _log(f"image: test accuracy {acc:.3f}")
    return pack(model, "model")


def _facts(seed: int) -> Arrays:
    task = facts()
    model = HookedTransformer(task.vocab, 32, 2, 4, 3, seed=seed)

    def loss(step: int) -> nn.Tensor:
        return nn.cross_entropy(model(task.tokens)[:, -1], task.objects)

    _log(f"facts: final loss {_adam(model, loss, 1500, 5e-3):.3f}")
    with nn.no_grad():
        acc = float((model(task.tokens).data[:, -1].argmax(1) == task.objects).mean())
    _log(f"facts: accuracy {acc:.3f}")
    out: dict[str, Any] = pack(model, "model")
    names = [f"blocks.{i}.hook_mlp_{io}" for i in range(2) for io in ("in", "out")]
    with nn.no_grad():
        _, cache = run_with_cache(model, task.tokens, names=names)
    for i in range(2):
        xin = cache[f"blocks.{i}.hook_mlp_in"].reshape(-1, 32)
        yout = cache[f"blocks.{i}.hook_mlp_out"].reshape(-1, 32)
        tc = train_dictionary(xin, yout, n_latents=64, l1=3e-3, steps=3000, lr=3e-3, seed=seed)
        out |= pack(tc, f"tc{i}")
    _log("facts: 2 transcoders")
    return out


def build(seed: int) -> dict[str, Arrays]:
    """Train every model and return ``{slug: arrays}``."""
    return {
        "induction": _induction(seed),
        "ioi": _ioi(seed),
        "othello": _othello(seed),
        "grokking": _grokking(seed),
        "superposition": _superposition(seed),
        "image": _image(seed),
        "facts": _facts(seed),
    }
