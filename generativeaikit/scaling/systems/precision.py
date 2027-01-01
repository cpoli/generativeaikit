"""Scaling laws for precision: what quantizing a trained model costs.

Kumar et al. (2024) round the weights of language models after training and find that the
loss this adds grows with the training data: a model that has packed more into its weights
loses more when they are rounded. At low precision, more pretraining can therefore make the
deployed model worse.
"""

from __future__ import annotations

import copy

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit._validation import integer
from generativeaikit.efficiency.systems.quantization import absmax_quantize
from generativeaikit.scaling.core.base import Corpus, FloatArray, PrecisionFit
from generativeaikit.scaling.systems.fitting import _positive, _rmse
from generativeaikit.scaling.systems.training import _evaluate, _windows

__all__ = ["fit_precision", "quantization_degradation", "quantize_model"]


def quantize_model(model: nn.TinyGPT, bits: int) -> nn.TinyGPT:
    """Copy a language model with its weight matrices rounded to ``bits`` bits.

    Parameters
    ----------
    model : generativeaikit.neural.TinyGPT
        The trained model, left unchanged.
    bits : int
        Bits per weight, from 2 to 16, with one scale per column. Vectors such as the
        gains of the norms keep full precision.

    Returns
    -------
    generativeaikit.neural.TinyGPT
        The rounded copy.

    Examples
    --------
    >>> from generativeaikit.scaling import make_model
    >>> model = make_model(10, 8)
    >>> rounded = quantize_model(model, 2)
    >>> max(np.unique(p.data[:, 0]).size for p in rounded.parameters() if p.data.ndim == 2)
    3
    """
    integer(bits, "bits", minimum=2)
    out = copy.deepcopy(model)
    for p in out.parameters():
        if p.data.ndim == 2:
            p.data = absmax_quantize(p.data, bits, axis=0).dequantize()
    return out


def quantization_degradation(
    model: nn.TinyGPT,
    corpus: Corpus,
    bits: npt.ArrayLike,
    *,
    context: int = 32,
    n_windows: int = 128,
) -> FloatArray:
    """Validation loss that rounding the weights adds, at each precision.

    Parameters
    ----------
    model : TinyGPT
        The trained model, left unchanged.
    corpus : generativeaikit.scaling.core.base.Corpus
        The corpus whose validation split is scored.
    bits : array_like
        ``(B,)`` bits per weight, from 2 to 16.
    context : int
        Tokens per validation window, at most the context the model was built with.
    n_windows : int
        Validation windows scored.

    Returns
    -------
    numpy.ndarray
        ``(B,)`` loss increases in nats per token. They can be slightly negative when the
        rounding is fine.

    Examples
    --------
    >>> from generativeaikit.scaling import text_corpus, train_lm
    >>> corpus = text_corpus()
    >>> run = train_lm(corpus, 8, 20)
    >>> coarse, fine = quantization_degradation(run.model, corpus, [2, 12])
    >>> bool(abs(fine) < 1e-3 < abs(coarse))
    True
    """
    x, y = _windows(corpus.val, context, n_windows)
    base = _evaluate(model, x, y)
    levels = [int(b) for b in np.asarray(bits).ravel()]
    return np.array([_evaluate(quantize_model(model, b), x, y) - base for b in levels])


def fit_precision(
    N: npt.ArrayLike, D: npt.ArrayLike, bits: npt.ArrayLike, degradation: npt.ArrayLike
) -> PrecisionFit:
    """Fit ``C (D^gamma_D / N^gamma_N) exp(-P / gamma_post)`` to quantization losses.

    Parameters
    ----------
    N : array_like
        ``(R,)`` parameter counts, at least two values.
    D : array_like
        ``(R,)`` training tokens, at least two values.
    bits : array_like
        ``(R,)`` precisions after training, at least two values.
    degradation : array_like
        ``(R,)`` positive increases of the loss over the unrounded model, at least five.

    Returns
    -------
    PrecisionFit
        The fit, which is linear least squares on ``log degradation``.

    References
    ----------
    Kumar, T. et al. (2024). Scaling laws for precision. arXiv:2411.04330.

    Examples
    --------
    >>> true = PrecisionFit(C=0.1, gamma_D=0.5, gamma_N=0.3, gamma_post=0.8, rmse=0.0)
    >>> grid = np.meshgrid([1e3, 1e4], [1e5, 1e6], [3, 4, 5])
    >>> N, D, P = (g.ravel() for g in grid)
    >>> fit = fit_precision(N, D, P, true.predict(N, D, P))
    >>> round(fit.gamma_D, 6), round(fit.gamma_post, 6)
    (0.5, 0.8)
    """
    n, tokens = _positive(N, "N"), _positive(D, "D")
    P, y = _positive(bits, "bits"), _positive(degradation, "degradation")
    if not n.shape == tokens.shape == P.shape == y.shape or y.size < 5:
        raise ValueError("N, D, bits and degradation must be equally long, with at least 5 runs")
    design = np.stack([np.ones(y.size), np.log(tokens), -np.log(n), -P], axis=1)
    k, _, rank, _ = np.linalg.lstsq(design, np.log(y), rcond=None)
    if rank < 4:
        raise ValueError("N, D and bits must each vary on their own")
    return PrecisionFit(
        C=float(np.exp(k[0])),
        gamma_D=float(k[1]),
        gamma_N=float(k[2]),
        gamma_post=float(1 / k[3]),
        rmse=_rmse(design @ k - np.log(y)),
    )
