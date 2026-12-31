"""Calibration: reliability diagrams, expected calibration error and temperature scaling.

C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On calibration of modern neural
networks", *ICML* (2017).
M. P. Naeini, G. F. Cooper and M. Hauskrecht, "Obtaining well calibrated
probabilities using Bayesian binning", *AAAI* (2015).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import (
    ReliabilityDiagram,
    SyntheticLogits,
    TemperatureScaling,
)
from generativeaikit.evaluation.utils.numerics import log_softmax, softmax

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:
    FloatArray = IntArray = np.ndarray

__all__ = [
    "fit_temperature",
    "nll",
    "nll_temperature_gradient",
    "reliability_diagram",
    "synthetic_logits",
]


def synthetic_logits(
    n: int, classes: int, true_temperature: float, seed: int, spread: float = 2.0
) -> SyntheticLogits:
    """Logits :math:`T^\\star z` with labels drawn from :math:`\\mathrm{softmax}(z)`.

    :math:`z` has i.i.d. :math:`\\mathcal{N}(0, \\text{spread}^2)` entries, so
    :math:`\\mathrm{softmax}(z)` is calibrated by construction and ``T* > 1`` makes the
    reported logits overconfident, as Guo et al. found for deep networks.

    Parameters
    ----------
    n : int
        Number of examples.
    classes : int
        Number of classes, at least 2.
    true_temperature : float
        The factor ``T*`` that multiplies the calibrated logits.
    seed : int
        Seed of the random generator.
    spread : float, default 2.0
        Standard deviation of the calibrated logits.

    Returns
    -------
    SyntheticLogits
        Logits ``(n, classes)``, labels ``(n,)`` and the true temperature.
    """
    v.integer(n, "n", 1)
    v.integer(classes, "classes", 2)
    v.positive(true_temperature, "true_temperature")
    v.seed(seed)
    rng = np.random.default_rng(seed)
    z = spread * rng.standard_normal((n, classes))
    cdf = np.cumsum(softmax(z, axis=1), axis=1)
    labels = (rng.random((n, 1)) > cdf).sum(1).clip(0, classes - 1).astype(np.int64)
    return SyntheticLogits(true_temperature * z, labels, float(true_temperature))


def reliability_diagram(probs: FloatArray, labels: IntArray, bins: int = 15) -> ReliabilityDiagram:
    """Bin the top-class confidence into ``bins`` equal-width bins on (0, 1].

    .. math::

       \\mathrm{ECE} = \\sum_b \\frac{n_b}{N}\\,|\\mathrm{acc}_b - \\mathrm{conf}_b|,
       \\qquad \\mathrm{MCE} = \\max_b |\\mathrm{acc}_b - \\mathrm{conf}_b|.

    Parameters
    ----------
    probs : numpy.ndarray
        ``(n, classes)`` predicted probabilities; rows sum to 1.
    labels : numpy.ndarray of int
        ``(n,)`` true classes.
    bins : int, default 15
        Number of equal-width confidence bins.

    Returns
    -------
    ReliabilityDiagram
        Count, accuracy and mean confidence per bin, with ECE and MCE.

    Examples
    --------
    >>> d = reliability_diagram(np.array([[0.9, 0.1], [0.2, 0.8]]), np.array([0, 0]), bins=10)
    >>> round(d.ece, 6), round(d.mce, 6)
    (0.45, 0.8)
    """
    v.array(probs, "probs", ndim=2, kind="f")
    v.integer(bins, "bins", 1)
    if len(labels) != len(probs):
        raise ValueError("probs and labels need the same number of rows")
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(np.float64)
    idx = np.clip(np.ceil(conf * bins).astype(np.int64) - 1, 0, bins - 1)
    counts = np.bincount(idx, minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_conf = np.bincount(idx, conf, bins) / counts
        acc = np.bincount(idx, correct, bins) / counts
    gap = np.abs(acc - mean_conf)
    full = counts > 0
    ece = float((counts[full] * gap[full]).sum() / len(conf))
    return ReliabilityDiagram(
        np.linspace(0, 1, bins + 1),
        mean_conf,
        acc,
        counts.astype(np.int64),
        ece,
        float(gap[full].max()),
    )


def nll(logits: FloatArray, labels: IntArray, temperature: float = 1.0) -> float:
    """Mean :math:`-\\log \\mathrm{softmax}(z/T)_y`.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(n, classes)`` logits.
    labels : numpy.ndarray of int
        ``(n,)`` true classes.
    temperature : float, default 1.0
        Temperature ``T`` that divides the logits.

    Returns
    -------
    float
        Mean negative log-likelihood, in nats.
    """
    lp = log_softmax(logits / temperature, axis=1)
    return float(-lp[np.arange(len(labels)), labels].mean())


def nll_temperature_gradient(logits: FloatArray, labels: IntArray, temperature: float) -> float:
    """Hand-written :math:`\\partial\\,\\mathrm{NLL}/\\partial T`.

    It equals :math:`\\mathbb{E}[z_y - \\mathbb{E}_p z] / T^2`.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(n, classes)`` logits.
    labels : numpy.ndarray of int
        ``(n,)`` true classes.
    temperature : float
        Temperature ``T`` at which to take the derivative.

    Returns
    -------
    float
        The derivative.
    """
    p = softmax(logits / temperature, axis=1)
    z_y = logits[np.arange(len(labels)), labels]
    return float((z_y - (p * logits).sum(1)).mean() / temperature**2)


def fit_temperature(
    logits: FloatArray, labels: IntArray, iterations: int = 100, tol: float = 1e-10
) -> TemperatureScaling:
    """Minimise the NLL over one scalar :math:`T` on held-out data.

    Gradient descent on :math:`u = \\log T` with Armijo backtracking. Dividing by
    :math:`T` never changes the argmax, so accuracy is untouched.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(n, classes)`` logits.
    labels : numpy.ndarray of int
        ``(n,)`` true classes.
    iterations : int, default 100
        Largest number of descent steps.
    tol : float, default 1e-10
        Stop once a step lowers the NLL by less than this.

    Returns
    -------
    TemperatureScaling
        The fitted temperature, the NLL before and after, and the path of ``T``.
    """
    v.array(logits, "logits", ndim=2, kind="f")
    v.integer(iterations, "iterations", 1)
    u = 0.0
    loss = nll(logits, labels, 1.0)
    before = loss
    history = [1.0]
    for _ in range(iterations):
        t = float(np.exp(u))
        g = nll_temperature_gradient(logits, labels, t) * t
        step = 1.0
        new = nll(logits, labels, float(np.exp(u - g)))
        while new > loss - 0.5 * step * g * g and step > 1e-12:
            step /= 2
            new = nll(logits, labels, float(np.exp(u - step * g)))
        if loss - new < tol:  # converged, or no step decreases the loss
            break
        u -= step * g
        loss = new
        history.append(float(np.exp(u)))
    return TemperatureScaling(float(np.exp(u)), before, loss, np.array(history))
