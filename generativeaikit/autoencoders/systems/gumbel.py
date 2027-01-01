"""The Gumbel-softmax (Jang et al. 2016; Maddison et al. 2016): gradients through a choice.

Adding Gumbel noise to the logits and taking the largest draws an exact categorical sample,
but the argmax has no gradient. Replacing it by a softmax at temperature :math:`\\tau` gives

.. math::

    y_i = \\frac{\\exp((\\ell_i + g_i) / \\tau)}{\\sum_j \\exp((\\ell_j + g_j) / \\tau)},
    \\qquad g_i \\sim \\mathrm{Gumbel}(0, 1),

a nearly one-hot vector that can be differentiated like the reparameterized Gaussian of a VAE.
A high temperature gives smooth but biased gradients; a low one gives nearly unbiased
gradients with a large variance.

References
----------
Jang, E., Gu, S. and Poole, B. (2016). Categorical reparameterization with Gumbel-softmax.
arXiv:1611.01144.

Maddison, C. J., Mnih, A. and Teh, Y. W. (2016). The Concrete distribution: a continuous
relaxation of discrete random variables. arXiv:1611.00712.
"""

from __future__ import annotations

import numpy as np

from ... import _validation
from ... import neural as nn
from ...constants import DEFAULT_SEED
from ..core.base import FloatArray

__all__ = ["categorical_gradients", "exact_categorical_gradient", "gumbel_noise", "gumbel_softmax"]


def gumbel_noise(shape: tuple[int, ...], seed: int = DEFAULT_SEED) -> FloatArray:
    """Draw standard Gumbel noise, :math:`-\\log(-\\log u)` with uniform :math:`u`.

    Parameters
    ----------
    shape : tuple of int
        The shape of the output.
    seed : int
        The random seed.

    Returns
    -------
    numpy.ndarray
        Independent samples, whose mean is Euler's constant 0.5772.

    Examples
    --------
    >>> gumbel_noise((2, 3)).shape
    (2, 3)
    """
    _validation.seed(seed)
    out: FloatArray = np.random.default_rng(seed).gumbel(size=shape)
    return out


def gumbel_softmax(
    logits: nn.Tensor, noise: FloatArray, temperature: float, hard: bool = False
) -> nn.Tensor:
    """Draw relaxed one-hot samples that pass gradients to the logits.

    Parameters
    ----------
    logits : Tensor
        ``(..., k)`` unnormalized log-probabilities.
    noise : numpy.ndarray
        Gumbel noise of the same shape, from :func:`gumbel_noise`.
    temperature : float
        The softmax temperature :math:`\\tau`. Samples become one-hot as it falls to 0.
    hard : bool
        If true, return exact one-hot samples and use the gradient of the relaxed ones (the
        straight-through estimator).

    Returns
    -------
    Tensor
        ``(..., k)`` samples that sum to 1 over the last axis.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> y = gumbel_softmax(nn.Tensor(np.zeros((1, 3))), np.array([[0.0, 1.0, 0.0]]), 1.0)
    >>> y.data.round(3).tolist()
    [[0.212, 0.576, 0.212]]
    """
    _validation.array(noise, "noise", shape=logits.data.shape, kind="f")
    _validation.positive(temperature, "temperature")
    soft = nn.softmax((logits + noise) / temperature, axis=-1)
    if not hard:
        return soft
    one_hot = np.eye(noise.shape[-1])[soft.data.argmax(axis=-1)]
    # The value is one_hot; the constant carries no gradient.
    out: nn.Tensor = soft + (one_hot - soft.data)
    return out


def exact_categorical_gradient(logits: FloatArray, target: FloatArray) -> FloatArray:
    """The exact gradient of :math:`\\mathbb E \\lVert y - t \\rVert^2` over one-hot ``y``.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(k,)`` logits of the categorical distribution of ``y``.
    target : numpy.ndarray
        The ``(k,)`` vector ``t``.

    Returns
    -------
    numpy.ndarray
        The ``(k,)`` gradient with respect to the logits.

    Examples
    --------
    >>> import numpy as np
    >>> exact_categorical_gradient(np.zeros(2), np.array([1.0, 0.0])).tolist()
    [-0.5, 0.5]
    """
    _validation.array(logits, "logits", ndim=1, kind="f")
    _validation.array(target, "target", shape=logits.shape, kind="f")
    p = np.exp(logits - np.max(logits))
    p /= p.sum()
    cost = ((np.eye(len(p)) - target) ** 2).sum(axis=1)
    out: FloatArray = p * (cost - p @ cost)
    return out


def categorical_gradients(
    logits: FloatArray,
    target: FloatArray,
    n: int,
    method: str = "gumbel",
    temperature: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> FloatArray:
    """Single-sample estimates of :func:`exact_categorical_gradient`, to compare estimators.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(k,)`` logits of the categorical distribution of ``y``.
    target : numpy.ndarray
        The ``(k,)`` vector ``t`` of the cost :math:`\\lVert y - t \\rVert^2`.
    n : int
        The number of independent estimates.
    method : {"gumbel", "straight-through", "score"}
        Differentiate through the relaxed sample, through the hard sample with the relaxed
        gradient, or use the score function (REINFORCE)
        :math:`f(y) \\nabla \\log p(y)` without a baseline.
    temperature : float
        The softmax temperature; ``"score"`` ignores it.
    seed : int
        The seed of the noise.

    Returns
    -------
    numpy.ndarray
        ``(n, k)`` gradient estimates.

    Raises
    ------
    ValueError
        ``method`` is unknown.

    Examples
    --------
    >>> import numpy as np
    >>> logits, target = np.zeros(2), np.array([1.0, 0.0])
    >>> g = categorical_gradients(logits, target, 100000, method="score")
    >>> np.allclose(g.mean(axis=0), [-0.5, 0.5], atol=0.02)
    True
    """
    _validation.array(logits, "logits", ndim=1, kind="f")
    _validation.array(target, "target", shape=logits.shape, kind="f")
    _validation.integer(n, "n", minimum=1)
    if method not in ("gumbel", "straight-through", "score"):
        raise ValueError("method must be 'gumbel', 'straight-through' or 'score'")
    k = len(logits)
    noise = gumbel_noise((n, k), seed)
    rows = nn.Tensor(np.tile(logits, (n, 1)), requires_grad=True)
    if method == "score":
        choice = (logits + noise).argmax(axis=1)
        cost = ((np.eye(k)[choice] - target) ** 2).sum(axis=1)
        loss = (nn.log_softmax(rows, axis=-1) * (cost[:, None] * np.eye(k)[choice])).sum()
    else:
        y = gumbel_softmax(rows, noise, temperature, hard=method == "straight-through")
        loss = ((y - target) ** 2).sum()
    loss.backward()
    out: FloatArray = np.asarray(rows.grad, dtype=np.float64)
    return out
