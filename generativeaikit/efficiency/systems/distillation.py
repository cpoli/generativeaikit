"""Model compression by mimicry: MUNGE pseudo-data and temperature distillation."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn

__all__ = ["distillation_loss", "munge", "soft_targets"]

Array = npt.NDArray[Any]


def soft_targets(logits: Array, temperature: float = 1.0) -> Array:
    """The softened class probabilities ``softmax(z / T)``.

    ``T = 1`` is the ordinary softmax; a larger ``T`` spreads the mass and shows how the
    teacher ranks the wrong classes.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(..., K)`` logits ``z``; the softmax runs along the last axis.
    temperature : float
        ``T``, positive.

    Returns
    -------
    numpy.ndarray
        ``(..., K)`` probabilities, each row summing to 1.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> ef.soft_targets(np.array([0.0, np.log(3.0)])).round(6).tolist()
    [0.25, 0.75]
    """
    _validation.positive(temperature, "temperature")
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return np.asarray(e / e.sum(axis=-1, keepdims=True))


def distillation_loss(
    student: nn.Tensor,
    teacher: Array,
    temperature: float = 1.0,
    alpha: float = 1.0,
    targets: Array | None = None,
) -> nn.Tensor:
    """``alpha T^2 KL(p_T || q_T) + (1 - alpha) CE(q_1, y)``, averaged over rows.

    ``p_T`` and ``q_T`` are the teacher's and the student's softmax at temperature ``T``.
    The ``T^2`` keeps the soft-target gradient, ``T (q_T - p_T)``, on the same scale as
    the hard-target one as ``T`` changes; for large ``T`` and zero-mean logits it tends
    to ``(z - v) / K``, so distillation becomes logit matching.

    Parameters
    ----------
    student : generativeaikit.neural.Tensor
        ``(N, K)`` student logits ``z``.
    teacher : numpy.ndarray
        ``(N, K)`` teacher logits ``v``.
    temperature : float
        ``T``, positive.
    alpha : float
        Weight of the soft targets, in ``[0, 1]``; the hard targets get ``1 - alpha``.
    targets : numpy.ndarray, optional
        ``(N,)`` labels; required when ``alpha < 1``.

    Returns
    -------
    generativeaikit.neural.Tensor
        The scalar loss.

    References
    ----------
    Hinton, Vinyals and Dean, *Distilling the Knowledge in a Neural Network*, NIPS Deep
    Learning Workshop 2015, Section 2 and 2.1.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> z = np.array([[1.0, 2.0, 0.5]])
    >>> abs(ef.distillation_loss(nn.Tensor(z), z, temperature=4.0).item()) < 1e-12
    True
    """
    _validation.positive(temperature, "temperature")
    _validation.probability(alpha, "alpha")
    teacher = _validation.array(teacher, "teacher", shape=student.shape)
    if student.ndim != 2:
        raise ValueError(f"student logits must be (N, K), not {student.shape}")
    if alpha < 1 and targets is None:
        raise ValueError("alpha < 1 needs hard targets")
    T = float(temperature)
    p = soft_targets(teacher, T)
    log_p = np.log(np.where(p > 0, p, 1.0))
    kl = (nn.Tensor(p) * (nn.Tensor(log_p) - nn.log_softmax(student / T))).sum(axis=-1).mean()
    loss = kl * (alpha * T * T)
    if alpha < 1:
        loss = loss + nn.cross_entropy(student, np.asarray(targets)) * (1.0 - alpha)
    return loss


def munge(x: Array, n: int, p: float = 0.5, s: float = 1.0, seed: int = 0) -> Array:
    """MUNGE pseudo-examples for training a small mimic model on a teacher's labels.

    Each pass visits every example ``e`` with its nearest neighbour ``e'`` and, for each
    attribute with probability ``p``, replaces ``e_a`` by a draw from
    ``N(e'_a, |e_a - e'_a| / s)``. Passes repeat until ``n`` examples exist. Small ``s``
    spreads the samples; large ``s`` keeps them on the data. (The original also
    perturbs ``e'`` symmetrically and handles nominal attributes; this is the continuous,
    one-sided version.)

    Parameters
    ----------
    x : numpy.ndarray
        ``(m, d)`` real-valued training inputs, ``m >= 2``.
    n : int
        Number of pseudo-examples.
    p : float
        Swap probability per attribute.
    s : float
        Local variance parameter.
    seed : int
        Seed.

    Returns
    -------
    numpy.ndarray
        ``(n, d)``.

    References
    ----------
    Buciluǎ, Caruana and Niculescu-Mizil, *Model Compression*, KDD 2006, Section 4.3
    and Figure 1.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> x = np.array([[0.0, 0.0], [1.0, 1.0], [5.0, 5.0]])
    >>> ef.munge(x, 4, p=0.0).tolist()
    [[0.0, 0.0], [1.0, 1.0], [5.0, 5.0], [0.0, 0.0]]
    """
    x = _validation.array(x, "x", ndim=2)
    _validation.integer(n, "n")
    _validation.probability(p, "p")
    _validation.positive(s, "s")
    if x.shape[0] < 2:
        raise ValueError("munge needs at least two examples")
    rng = np.random.default_rng(seed)
    d2 = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(d2, np.inf)
    near = x[np.argmin(d2, axis=1)]
    sd = np.abs(x - near) / s
    out = []
    for _ in range(-(-n // x.shape[0])):
        swap = rng.random(x.shape) < p
        out.append(np.where(swap, rng.normal(near, sd), x))
    return np.concatenate(out)[:n] if out else np.zeros((0, x.shape[1]))
