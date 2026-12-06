"""Hopfield networks: Hebbian associative memory and its modern, attention-shaped successor.

Hopfield (1982) stored :math:`\\pm 1` patterns in symmetric weights
:math:`W = \\tfrac1N\\sum_\\mu \\xi^\\mu \\xi^{\\mu\\top}` and showed that asynchronous updates
never raise the energy :math:`E = -\\tfrac12 s^\\top W s`. Ramsauer et al. (2021) replaced the
quadratic energy by a log-sum-exp; its one-step update is softmax attention.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.recurrent.core.base import CapacityCurve, HopfieldNetwork, HopfieldRecall
from generativeaikit.recurrent.utils.checks import FloatArray, float_array

__all__ = [
    "capacity_curve",
    "hebbian",
    "hopfield_energy",
    "hopfield_recall",
    "modern_energy",
    "modern_retrieve",
    "modern_update",
    "random_patterns",
]


def random_patterns(P: int, N: int, seed: int) -> FloatArray:
    """``P`` independent uniform patterns of ``N`` spins :math:`\\pm 1`.

    Examples
    --------
    >>> random_patterns(2, 3, 0).shape
    (2, 3)
    """
    _validation.integer(P, "P", 1)
    _validation.integer(N, "N", 1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0]), size=(P, N))


def _spins(x: FloatArray, name: str) -> FloatArray:
    arr = float_array(x, name, x.ndim if isinstance(x, np.ndarray) else 1)
    if not np.all(np.abs(arr) == 1.0):
        raise ValueError(f"{name} must contain only -1 and +1")
    return arr


def hebbian(patterns: FloatArray) -> HopfieldNetwork:
    """Store ``(P, N)`` patterns by the Hebb rule with a zero diagonal (Hopfield, 1982, eq. 2).

    Examples
    --------
    >>> hebbian(np.array([[1.0, -1.0]])).weights.tolist()
    [[0.0, -0.5], [-0.5, 0.0]]
    """
    X = _spins(patterns, "patterns")
    if X.ndim != 2:
        raise ValueError("patterns must be (P, N)")
    W = X.T @ X / X.shape[1]
    np.fill_diagonal(W, 0.0)
    return HopfieldNetwork(weights=W, patterns=X.copy())


def hopfield_energy(net: HopfieldNetwork, s: FloatArray) -> float:
    """:math:`E(s) = -\\tfrac12 s^\\top W s` (Hopfield, 1982, eq. 7)."""
    return float(-0.5 * s @ net.weights @ s)


def hopfield_recall(
    net: HopfieldNetwork, cue: FloatArray, sweeps: int = 5, seed: int = 0
) -> HopfieldRecall:
    """Asynchronous recall, one neuron at a time: :math:`s_i \\leftarrow \\mathrm{sgn}(W_i s)`.

    Neurons are visited in a fresh random order each sweep; a zero field leaves the spin
    unchanged. Each flip lowers :math:`E` or leaves it unchanged.

    Returns
    -------
    HopfieldRecall
        States and energies after each sweep, starting with the cue.
    """
    s = _spins(cue, "cue").copy()
    if s.shape != (net.weights.shape[0],):
        raise ValueError("cue must have one spin per neuron")
    _validation.integer(sweeps, "sweeps", 1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    states, energies = [s.copy()], [hopfield_energy(net, s)]
    for _ in range(sweeps):
        for i in rng.permutation(s.size):
            h = net.weights[i] @ s
            if h != 0.0:
                s[i] = np.sign(h)
        states.append(s.copy())
        energies.append(hopfield_energy(net, s))
    return HopfieldRecall(states=np.array(states), energies=np.array(energies))


def capacity_curve(N: int, loads: FloatArray, seed: int = 0, sweeps: int = 4) -> CapacityCurve:
    """Mean overlap :math:`m = \\xi \\cdot s / N` from each stored pattern, by load.

    All patterns are relaxed together, one neuron at a time. Retrieval stays near
    :math:`m = 1` below :math:`\\alpha_c \\approx 0.138` and collapses above it
    (Amit, Gutfreund and Sompolinsky, 1985).

    Returns
    -------
    CapacityCurve
        ``success`` holds the mean overlap at each load.
    """
    _validation.integer(N, "N", 2)
    L = float_array(loads, "loads", 1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    overlap = np.empty(L.size)
    for j, load in enumerate(L):
        P = max(1, round(load * N))
        net = hebbian(random_patterns(P, N, int(rng.integers(2**31))))
        S = net.patterns.copy()
        for _ in range(sweeps):
            for i in rng.permutation(N):
                h = S @ net.weights[i]
                S[:, i] = np.where(h != 0.0, np.sign(h), S[:, i])
        overlap[j] = np.mean(np.einsum("pn,pn->p", S, net.patterns) / N)
    return CapacityCurve(loads=L.copy(), success=overlap)


def modern_energy(X: FloatArray, xi: FloatArray, beta: float) -> float:
    """The modern Hopfield energy.

    .. math:: E(\\xi) = -\\beta^{-1}\\log\\sum_\\mu e^{\\beta x_\\mu^\\top \\xi}
              + \\tfrac12 \\xi^\\top\\xi

    Ramsauer et al. (2021), eq. 2, without the constant terms.
    """
    z = beta * (X @ xi)
    m = np.max(z)
    return float(-(m + np.log(np.exp(z - m).sum())) / beta + 0.5 * xi @ xi)


def modern_update(X: FloatArray, xi: FloatArray, beta: float) -> FloatArray:
    """A modern Hopfield update, :math:`\\xi \\leftarrow X^\\top \\mathrm{softmax}(\\beta X \\xi)`.

    Ramsauer et al. (2021), eq. 3: attention with query :math:`\\xi`, keys and values the
    stored rows of ``X``, and inverse temperature :math:`\\beta`.

    Examples
    --------
    >>> X = np.array([[1.0, 0.0], [0.0, 1.0]])
    >>> modern_update(X, np.array([1.0, 0.0]), 50.0).round(6).tolist()
    [1.0, 0.0]
    """
    Xm = float_array(X, "X", 2)
    q = float_array(xi, "xi", 1)
    _validation.positive(beta, "beta")
    z = beta * (Xm @ q)
    p = np.exp(z - np.max(z))
    return np.asarray(Xm.T @ (p / p.sum()), dtype=np.float64)


def modern_retrieve(X: FloatArray, xi: FloatArray, beta: float, steps: int = 3) -> HopfieldRecall:
    """Iterate :func:`modern_update`; the energy never increases (Ramsauer et al., 2021, thm. 1).

    Returns
    -------
    HopfieldRecall
        States and :func:`modern_energy` after each step, starting with the query.
    """
    _validation.integer(steps, "steps", 1)
    s = float_array(xi, "xi", 1)
    states, energies = [s], [modern_energy(X, s, beta)]
    for _ in range(steps):
        s = modern_update(X, s, beta)
        states.append(s)
        energies.append(modern_energy(X, s, beta))
    return HopfieldRecall(states=np.array(states), energies=np.array(energies))
