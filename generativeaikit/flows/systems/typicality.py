"""Likelihood and out-of-distribution data (Nalisnick, Matsukawa, Teh, Gorur and
Lakshminarayanan 2019).

A flow gives exact likelihoods, so flagging inputs of low likelihood looks like a sound
anomaly detector. It is not: flows trained on one image set give *higher* likelihood to
simpler ones. For a Gaussian model the reason is a formula,

``E_q log p - E_p log p = (tr(S^-1 S_p) - tr(S^-1 S_q) - (m_q - m)^T S^-1 (m_q - m)) / 2``,

which is positive whenever ``q`` sits inside ``p`` with less variance. The same authors then
proposed to test *typicality*: a batch is suspicious when its mean log-likelihood differs
from the model's entropy, whether it is too low or too high.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

__all__ = ["gaussian_likelihood_gap", "typicality_scores"]

Array = npt.NDArray[np.float64]


def gaussian_likelihood_gap(
    cov_p: npt.ArrayLike, cov_q: npt.ArrayLike, shift: npt.ArrayLike | float = 0.0
) -> float:
    """``E_q[log p] - E_p[log p]`` for a Gaussian model ``p`` and any ``q`` with known moments.

    Parameters
    ----------
    cov_p : array_like
        ``(d, d)`` covariance of the model, which is also the training distribution.
    cov_q : array_like
        ``(d, d)`` covariance of the other data.
    shift : array_like or float
        ``(d,)`` mean of ``q`` minus mean of ``p``, or one number for every coordinate.

    Returns
    -------
    float
        The gap in nats; positive when the model prefers data it was not trained on.

    Examples
    --------
    >>> gaussian_likelihood_gap(np.eye(64), 0.25 * np.eye(64))  # (64 - 16) / 2
    24.0
    """
    P, Q = np.asarray(cov_p, dtype=np.float64), np.asarray(cov_q, dtype=np.float64)
    m = np.broadcast_to(np.asarray(shift, dtype=np.float64), (len(P),))
    precision = np.linalg.inv(P)
    return float(0.5 * (np.trace(precision @ (P - Q)) - m @ precision @ m))


def typicality_scores(log_probs: npt.ArrayLike, reference: npt.ArrayLike, batch: int = 1) -> Array:
    """How far the mean log-likelihood of each batch is from that of held-out training data.

    The score is ``|mean_batch log p(x) - mean_reference log p(x)|``, the second term being
    minus an estimate of the model's entropy.

    Parameters
    ----------
    log_probs : array_like
        ``(n,)`` log-likelihoods of the inputs to test; a remainder that does not fill a
        batch is dropped.
    reference : array_like
        ``(m,)`` log-likelihoods of held-out data from the training distribution.
    batch : int
        Inputs tested together.

    Returns
    -------
    numpy.ndarray
        ``(n // batch,)`` scores in nats; larger is less typical.

    Raises
    ------
    ValueError
        ``batch`` below 1 or larger than ``n``.

    References
    ----------
    Nalisnick, E., Matsukawa, A., Teh, Y. W. and Lakshminarayanan, B. (2019). Detecting
    out-of-distribution inputs to deep generative models using typicality. arXiv:1906.02994.

    Examples
    --------
    >>> typicality_scores([-3.0, -1.0, 2.0, 4.0], reference=[-2.0, -2.0], batch=2).tolist()
    [0.0, 5.0]
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    if not 1 <= batch <= len(lp):
        raise ValueError(f"batch must be between 1 and {len(lp)}, not {batch}")
    means = lp[: len(lp) // batch * batch].reshape(-1, batch).mean(axis=1)
    return np.asarray(np.abs(means - np.mean(np.asarray(reference, dtype=np.float64))))
