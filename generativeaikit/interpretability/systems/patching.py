"""Activation patching and causal tracing: which activations *cause* a behaviour.

Activation patching (Vig et al. 2020; Geiger et al. 2021; Wang et al. 2022) runs a
*target* input with one activation copied from a *source* input that differs only in the
feature of interest, and measures how much of the source's behaviour comes back. Causal
tracing (Meng et al. 2022) is the noise variant: corrupt the subject's embeddings with
Gaussian noise, then restore one clean hidden state at a time.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import (
    CausalTrace,
    FloatArray,
    IntArray,
    PatchingResult,
)
from generativeaikit.interpretability.systems.hooks import Hook, patch_hook, run_with_cache
from generativeaikit.interpretability.systems.transformer import HookedTransformer

__all__ = [
    "causal_trace",
    "logit_difference",
    "patch_heads",
    "patch_scan",
    "residual_names",
]

Metric = Callable[[FloatArray], float]


def residual_names(model: HookedTransformer) -> list[str]:
    """The hook points of the residual stream, from input to output.

    ``blocks.0.hook_resid_pre``, then every block's ``hook_resid_post``.

    Parameters
    ----------
    model : HookedTransformer
        The model to name.

    Returns
    -------
    list of str
        ``L + 1`` names for ``L`` blocks.

    Examples
    --------
    >>> residual_names(HookedTransformer(4, 8, 2, 2, 4, seed=0))
    ['blocks.0.hook_resid_pre', 'blocks.0.hook_resid_post', 'blocks.1.hook_resid_post']
    """
    return ["blocks.0.hook_resid_pre"] + [
        f"blocks.{i}.hook_resid_post" for i in range(model.n_layers)
    ]


def logit_difference(
    logits: FloatArray, correct: IntArray, wrong: IntArray, position: int = -1
) -> float:
    """Mean of ``logits[i, position, correct[i]] - logits[i, position, wrong[i]]``.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(B, T, n_out)`` logits.
    correct : numpy.ndarray of int
        ``(B,)`` right answers.
    wrong : numpy.ndarray of int
        ``(B,)`` wrong answers to compare them with.
    position : int, default -1
        The token position to read; the last by default.

    Returns
    -------
    float
        Positive when the right answers win on average.

    Examples
    --------
    >>> import numpy as np
    >>> logits = np.array([[[0.0, 2.0, 1.0]]])
    >>> logit_difference(logits, np.array([1]), np.array([2]))
    1.0
    """
    last = np.asarray(logits)[:, position]
    rows = np.arange(len(last))
    return float(np.mean(last[rows, correct] - last[rows, wrong]))


def _logits(
    model: HookedTransformer, ids: IntArray, fns: dict[str, Hook] | None = None
) -> FloatArray:
    with nn.no_grad():
        out, _ = run_with_cache(model, ids, names=[], fns=fns)
    data: FloatArray = out.data
    return data


def patch_scan(
    model: HookedTransformer,
    source: IntArray,
    target: IntArray,
    names: Sequence[str],
    metric: Metric,
    per_position: bool = True,
) -> PatchingResult:
    """Patch each named activation (at each position) from ``source`` into ``target``.

    Parameters
    ----------
    model : HookedTransformer
        The model to run.
    source : numpy.ndarray of int
        ``(B, T)`` inputs that show the behaviour ``metric`` measures.
    target : numpy.ndarray of int
        ``(B, T)`` paired inputs that receive the patches.
    names : sequence of str
        Hook points whose outputs have the position on axis 1.
    metric : callable
        Maps ``(B, T, n_out)`` logits to a float.
    per_position : bool, default True
        Patch one position at a time, or the whole activation at once.

    Returns
    -------
    PatchingResult
        ``effects`` is ``(len(names), T)``, or ``(len(names), 1)`` when ``per_position`` is false.

    Raises
    ------
    ValueError
        If ``source`` and ``target`` differ in shape.

    Examples
    --------
    >>> import numpy as np
    >>> m = HookedTransformer(5, 8, 1, 2, 4, seed=0)
    >>> a, b = np.array([[1, 2, 3]]), np.array([[4, 2, 3]])
    >>> metric = lambda logits: float(logits[0, -1, 0])
    >>> r = patch_scan(m, a, b, ["blocks.0.hook_resid_post"], metric)
    >>> bool(np.isclose(r.effects[0, -1], r.clean)), bool(np.isclose(r.effects[0, 1], r.corrupt))
    (True, True)
    """
    _validation.array(source, "source", ndim=2, kind="iu")
    _validation.array(target, "target", ndim=2, kind="iu")
    if source.shape != target.shape:
        raise ValueError(f"source {source.shape} and target {target.shape} differ in shape")
    with nn.no_grad():
        clean_out, cache = run_with_cache(model, source, names=list(names))
    clean = metric(clean_out.data)
    corrupt = metric(_logits(model, target))
    T = source.shape[1]
    effects = np.empty((len(names), T if per_position else 1))
    for i, name in enumerate(names):
        for t in range(effects.shape[1]):
            index = (slice(None), t) if per_position else Ellipsis
            effects[i, t] = metric(_logits(model, target, {name: patch_hook(cache[name], index)}))
    return PatchingResult(names=tuple(names), effects=effects, clean=clean, corrupt=corrupt)


def patch_heads(
    model: HookedTransformer,
    source: IntArray,
    target: IntArray,
    metric: Metric,
    position: int | None = None,
) -> PatchingResult:
    """Patch each head's output ``z`` from ``source`` into ``target``.

    Parameters
    ----------
    model : HookedTransformer
        The model to run.
    source : numpy.ndarray of int
        ``(B, T)`` inputs that show the behaviour ``metric`` measures.
    target : numpy.ndarray of int
        ``(B, T)`` paired inputs that receive the patches.
    metric : callable
        Maps ``(B, T, n_out)`` logits to a float.
    position : int, optional
        The only position to patch; all by default.

    Returns
    -------
    PatchingResult
        ``effects`` is ``(L, H)``, one row per layer and one column per head, and ``names`` are
        the layers' ``hook_z`` points.

    Examples
    --------
    >>> import numpy as np
    >>> m = HookedTransformer(5, 8, 2, 2, 4, seed=0, mlp=False, norm=False)
    >>> metric = lambda logits: float(logits[0, -1, 0])
    >>> patch_heads(m, np.array([[1, 2]]), np.array([[3, 2]]), metric).effects.shape
    (2, 2)
    """
    names = [f"blocks.{i}.attn.hook_z" for i in range(model.n_layers)]
    with nn.no_grad():
        clean_out, cache = run_with_cache(model, source, names=names)
    clean = metric(clean_out.data)
    corrupt = metric(_logits(model, target))
    pos: slice | int = slice(None) if position is None else position
    effects = np.empty((model.n_layers, model.n_heads))
    for layer, name in enumerate(names):
        for head in range(model.n_heads):
            hook = patch_hook(cache[name], (slice(None), pos, head))
            effects[layer, head] = metric(_logits(model, target, {name: hook}))
    return PatchingResult(names=tuple(names), effects=effects, clean=clean, corrupt=corrupt)


def causal_trace(
    model: HookedTransformer,
    ids: IntArray,
    target: IntArray,
    noise_positions: Sequence[int],
    names: Sequence[str] | None = None,
    noise_scale: float | None = None,
    n_samples: int = 8,
    seed: int = 0,
) -> CausalTrace:
    """Causal tracing (Meng et al. 2022) of the probability of ``target`` at the last position.

    Parameters
    ----------
    model : HookedTransformer
        The model to trace.
    ids : numpy.ndarray of int
        ``(B, T)`` prompts.
    target : numpy.ndarray of int
        ``(B,)`` tokens whose probability is measured (for example the fact's object).
    noise_positions : sequence of int
        The positions (the subject) whose token embeddings are noised.
    names : sequence of str, optional
        Activations to restore; the residual stream (:func:`residual_names`) by default.
    noise_scale : float, optional
        Standard deviation of the noise; three times that of the embedding table by default, as in
        the paper.
    n_samples : int, default 8
        Noise draws per prompt.
    seed : int, default 0
        Seed of the noise.

    Returns
    -------
    CausalTrace
        Probabilities averaged over prompts and noise draws.

    Examples
    --------
    >>> import numpy as np
    >>> m = HookedTransformer(5, 8, 2, 2, 3, seed=0)
    >>> tr = causal_trace(m, np.array([[1, 2, 3]]), np.array([0]), [0])
    >>> tr.effects.shape, bool(np.isclose(tr.effects[-1, -1], tr.clean))
    ((3, 3), True)
    """
    _validation.array(ids, "ids", ndim=2, kind="iu")
    _validation.integer(n_samples, "n_samples", minimum=1)
    names = residual_names(model) if names is None else list(names)
    scale = 3.0 * float(model.tok.weight.data.std()) if noise_scale is None else noise_scale
    B, T = ids.shape
    rep = np.repeat(ids, n_samples, axis=0)
    rows = np.repeat(np.asarray(target), n_samples)
    noise = np.random.default_rng(seed).normal(0.0, scale, (len(rep), T, model.d_model))
    keep = np.zeros((1, T, 1))
    keep[0, list(noise_positions)] = 1.0
    noise = noise * keep

    def add_noise(out: nn.Tensor, name: str) -> nn.Tensor:
        return out + nn.Tensor(noise)

    def prob(fns: dict[str, Hook]) -> float:
        logits = _logits(model, rep, fns)[:, -1]
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return float(p[np.arange(len(rep)), rows].mean())

    with nn.no_grad():
        _, cache = run_with_cache(model, rep, names=list(names))
    clean = prob({})
    corrupt = prob({"hook_embed": add_noise})
    effects = np.empty((len(names), T))
    for i, name in enumerate(names):
        for t in range(T):
            fns = {"hook_embed": add_noise, name: patch_hook(cache[name], (slice(None), t))}
            effects[i, t] = prob(fns)
    return CausalTrace(names=tuple(names), effects=effects, clean=clean, corrupt=corrupt)
