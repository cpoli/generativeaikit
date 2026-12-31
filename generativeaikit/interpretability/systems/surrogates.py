"""Model-agnostic explanations over superpixels: LIME, exact Shapley values and Kernel SHAP.

An explanation is about ``m`` *features* (here image segments) that are either kept or
replaced by a baseline. ``value(z)`` is the model's score with coalition ``z`` kept.
LIME (Ribeiro et al. 2016) fits a locally weighted linear surrogate to random coalitions;
Shapley values (Shapley 1953) average each feature's marginal contribution over all
orders; Kernel SHAP (Lundberg and Lee 2017) recovers them as a weighted regression, and
with every coalition it is exact.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import product
from math import comb, factorial

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import (
    FloatArray,
    IntArray,
    ShapleyValues,
    SurrogateFit,
)

__all__ = [
    "all_coalitions",
    "coalition_values",
    "exact_shapley",
    "kernel_shap",
    "lime",
    "score_function",
]

ValueFn = Callable[[FloatArray], FloatArray]


def score_function(
    model: Callable[[nn.Tensor], nn.Tensor], target: int, prob: bool = False
) -> ValueFn:
    """The target logit (or probability) of ``model`` as a function of arrays.

    Parameters
    ----------
    model : callable
        Maps a ``(k, d)`` tensor to ``(k, c)`` logits.
    target : int
        The class to score.
    prob : bool, default False
        Return the softmax probability instead of the logit.

    Returns
    -------
    callable
        Maps ``(k, d)`` arrays to ``(k,)`` scores.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> f = score_function(nn.Linear(2, 2, rng=0), 0, prob=True)
    >>> f(np.zeros((3, 2))).tolist()
    [0.5, 0.5, 0.5]
    """

    def f(inputs: FloatArray) -> FloatArray:
        with nn.no_grad():
            logits = model(nn.Tensor(np.asarray(inputs, dtype=float)))
            if prob:
                logits = nn.softmax(logits)
        out: FloatArray = logits.data[:, target]
        return out

    return f


def all_coalitions(m: int) -> np.ndarray:
    """Every subset (coalition) of ``m`` features.

    Parameters
    ----------
    m : int
        Number of features.

    Returns
    -------
    numpy.ndarray of bool
        ``(2**m, m)`` flags, true for the features in the coalition.

    Examples
    --------
    >>> all_coalitions(2).astype(int).tolist()
    [[0, 0], [0, 1], [1, 0], [1, 1]]
    """
    _validation.integer(m, "m", minimum=1)
    return np.array(list(product([False, True], repeat=m)), dtype=bool)


def coalition_values(
    f: ValueFn,
    x: FloatArray,
    segments: IntArray,
    coalitions: np.ndarray,
    baseline: float | FloatArray = 0.0,
) -> FloatArray:
    """``f`` on ``x`` with only the segments in each coalition kept.

    Parameters
    ----------
    f : callable
        Maps ``(k, d)`` arrays to ``(k,)`` scores (see :func:`score_function`).
    x : numpy.ndarray
        ``(d,)`` input to explain.
    segments : numpy.ndarray of int
        ``(d,)`` segment index of each input, from 0 to ``m - 1``.
    coalitions : numpy.ndarray of bool
        ``(k, m)`` flags of the segments to keep.
    baseline : float or numpy.ndarray, default 0.0
        What replaces a dropped input: one value, or ``(d,)``.

    Returns
    -------
    numpy.ndarray
        ``(k,)`` scores.

    Examples
    --------
    >>> import numpy as np
    >>> f = lambda inputs: inputs.sum(axis=1)
    >>> coalition_values(f, np.array([1.0, 2.0]), np.array([0, 1]), all_coalitions(2)).tolist()
    [0.0, 2.0, 1.0, 3.0]
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    keep = np.asarray(coalitions, dtype=bool)[:, np.asarray(segments)]
    base = np.broadcast_to(np.asarray(baseline, dtype=float), x.shape)
    return np.asarray(f(np.where(keep, x, base)), dtype=float)


def exact_shapley(
    f: ValueFn, x: FloatArray, segments: IntArray, baseline: float | FloatArray = 0.0
) -> ShapleyValues:
    """Shapley values by enumerating all ``2**m`` coalitions (feasible for small ``m``).

    ``phi_i = sum_S |S|! (m - |S| - 1)! / m! * (v(S + i) - v(S))``.

    Parameters
    ----------
    f, x, segments, baseline
        As for :func:`coalition_values`.

    Returns
    -------
    ShapleyValues
        One value per segment.

    Examples
    --------
    >>> import numpy as np
    >>> f = lambda inputs: inputs[:, 0] * inputs[:, 1]
    >>> exact_shapley(f, np.array([1.0, 1.0]), np.array([0, 1])).values.tolist()
    [0.5, 0.5]
    """
    m = int(np.max(segments)) + 1
    z = all_coalitions(m)
    v = coalition_values(f, x, segments, z, baseline)
    index = {tuple(row): k for k, row in enumerate(z)}
    phi = np.zeros(m)
    for k, row in enumerate(z):
        size = int(row.sum())
        for i in np.flatnonzero(~row):
            with_i = row.copy()
            with_i[i] = True
            weight = factorial(size) * factorial(m - size - 1) / factorial(m)
            phi[i] += weight * (v[index[tuple(with_i)]] - v[k])
    return ShapleyValues(values=phi, base_value=float(v[0]))


def _shapley_kernel(m: int, size: IntArray) -> FloatArray:
    """The Kernel SHAP weight ``(m - 1) / (C(m, s) s (m - s))`` for ``0 < s < m``."""
    return np.array([(m - 1) / (comb(m, int(s)) * s * (m - s)) for s in size])


def kernel_shap(
    f: ValueFn,
    x: FloatArray,
    segments: IntArray,
    baseline: float | FloatArray = 0.0,
    n_samples: int | None = None,
    seed: int = 0,
) -> ShapleyValues:
    """Kernel SHAP: Shapley values from a weighted least-squares fit over coalitions.

    The empty and the full coalition enter as exact constraints (``phi_0 = v(empty)``,
    ``sum phi = v(full) - v(empty)``); the others are weighted by the Shapley kernel.

    Parameters
    ----------
    f, x, segments, baseline
        As for :func:`coalition_values`; at least two segments.
    n_samples : int, optional
        Random coalitions to draw; every coalition (exact Shapley values) by default. Empty and
        full draws are discarded, so slightly fewer may be used.
    seed : int, default 0
        Seed of the draws.

    Returns
    -------
    ShapleyValues
        One value per segment.

    Raises
    ------
    ValueError
        If there are fewer than two segments.

    Examples
    --------
    >>> import numpy as np
    >>> f = lambda inputs: inputs[:, 0] * inputs[:, 1] + inputs[:, 2]
    >>> x, seg = np.ones(3), np.arange(3)
    >>> bool(np.allclose(kernel_shap(f, x, seg).values, exact_shapley(f, x, seg).values))
    True
    """
    m = int(np.max(segments)) + 1
    if m < 2:
        raise ValueError("Kernel SHAP needs at least 2 features")
    if n_samples is None:
        z = all_coalitions(m)[1:-1]
    else:
        _validation.integer(n_samples, "n_samples", minimum=1)
        rng = np.random.default_rng(seed)
        z = rng.random((n_samples, m)) < 0.5
        size = z.sum(axis=1)
        z = z[(size > 0) & (size < m)]
    ends = coalition_values(f, x, segments, np.array([[False] * m, [True] * m]), baseline)
    v0, v1 = float(ends[0]), float(ends[1])
    v = coalition_values(f, x, segments, z, baseline)
    w = _shapley_kernel(m, z.sum(axis=1))
    zf = z.astype(float)
    design = zf[:, :-1] - zf[:, -1:]
    y = v - v0 - zf[:, -1] * (v1 - v0)
    sw = np.sqrt(w)[:, None]
    head = np.linalg.lstsq(design * sw, y * sw[:, 0], rcond=None)[0]
    phi = np.append(head, (v1 - v0) - head.sum())
    return ShapleyValues(values=phi, base_value=v0)


def lime(
    f: ValueFn,
    x: FloatArray,
    segments: IntArray,
    baseline: float | FloatArray = 0.0,
    n_samples: int = 200,
    kernel_width: float = 0.25,
    ridge: float = 1.0,
    seed: int = 0,
) -> SurrogateFit:
    """LIME: a ridge regression of ``f`` on random coalitions, weighted by closeness to ``x``.

    The proximity is ``exp(-d**2 / width**2)`` with ``d`` the cosine distance between the
    coalition and the all-kept one, the image default of Ribeiro et al.

    Parameters
    ----------
    f, x, segments, baseline
        As for :func:`coalition_values`.
    n_samples : int, default 200
        Random coalitions to draw; the all-kept one is always added.
    kernel_width : float, default 0.25
        The ``width`` of the proximity; smaller values fit closer to ``x``.
    ridge : float, default 1.0
        Ridge penalty on the coefficients, not on the intercept.
    seed : int, default 0
        Seed of the draws.

    Returns
    -------
    SurrogateFit
        The coefficients, one per segment, and the quality of the fit.

    Examples
    --------
    >>> import numpy as np
    >>> f = lambda inputs: 2 * inputs[:, 0] - inputs[:, 1]
    >>> fit = lime(f, np.ones(2), np.arange(2), ridge=0.0, seed=0)
    >>> np.round(fit.coef, 6).tolist()
    [2.0, -1.0]
    """
    _validation.integer(n_samples, "n_samples", minimum=1)
    _validation.positive(kernel_width, "kernel_width")
    m = int(np.max(segments)) + 1
    rng = np.random.default_rng(seed)
    z = np.vstack([np.ones((1, m), dtype=bool), rng.random((n_samples, m)) < 0.5])
    v = coalition_values(f, x, segments, z, baseline)
    zf = z.astype(float)
    cos = zf.sum(axis=1) / (np.sqrt(np.maximum(zf.sum(axis=1), 1e-12)) * np.sqrt(m))
    w = np.exp(-((1.0 - cos) ** 2) / kernel_width**2)
    design = np.hstack([np.ones((len(z), 1)), zf])
    penalty = ridge * np.diag(np.r_[0.0, np.ones(m)])
    gram = design.T @ (design * w[:, None]) + penalty
    beta = np.linalg.solve(gram, design.T @ (w * v))
    fitted = design @ beta
    mean = np.average(v, weights=w)
    total = float(np.sum(w * (v - mean) ** 2))
    score = 1.0 - float(np.sum(w * (v - fitted) ** 2)) / total if total > 0 else 1.0
    return SurrogateFit(coef=beta[1:], intercept=float(beta[0]), score=score)
