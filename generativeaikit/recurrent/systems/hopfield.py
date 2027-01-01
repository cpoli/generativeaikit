"""Hopfield networks: Hebbian associative memory and its modern, attention-shaped successor.

Hopfield (1982) stored :math:`\\pm 1` patterns in symmetric weights
:math:`W = \\tfrac1N\\sum_\\mu \\xi^\\mu \\xi^{\\mu\\top}` and showed that asynchronous updates
never raise the energy :math:`E = -\\tfrac12 s^\\top W s`. Ramsauer et al. (2021) replaced the
quadratic energy by a log-sum-exp; its one-step update is softmax attention. In between, Amit,
Gutfreund and Sompolinsky (1985) computed how many patterns the quadratic energy can hold, and
Krotov and Hopfield (2016) raised that number by raising its degree.
"""

from __future__ import annotations

import math

import numpy as np

from generativeaikit import _validation
from generativeaikit.recurrent.core.base import CapacityCurve, HopfieldNetwork, HopfieldRecall
from generativeaikit.recurrent.utils.checks import FloatArray, float_array

__all__ = [
    "ags_overlap",
    "capacity_curve",
    "critical_load",
    "dense_recall",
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

    Parameters
    ----------
    P
        Number of patterns.
    N
        Number of spins in each pattern.
    seed
        Seed of the random draw.

    Returns
    -------
    numpy.ndarray
        ``(P, N)`` array of ``-1.0`` and ``1.0``.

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

    Parameters
    ----------
    patterns
        ``(P, N)`` patterns of ``-1`` and ``1``, one per row.

    Returns
    -------
    HopfieldNetwork
        The ``(N, N)`` weights and a copy of the patterns.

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
    """The energy :math:`-\\tfrac12 s^\\top W s`, which recall never raises.

    Hopfield (1982), eq. 7.

    Parameters
    ----------
    net
        The network whose weights define the energy.
    s
        ``(N,)`` state of ``-1`` and ``1``.

    Returns
    -------
    float
        The energy; stored patterns sit near its local minima when the load is low.
    """
    return float(-0.5 * s @ net.weights @ s)


def hopfield_recall(
    net: HopfieldNetwork, cue: FloatArray, sweeps: int = 5, seed: int = 0
) -> HopfieldRecall:
    """Asynchronous recall, one neuron at a time: :math:`s_i \\leftarrow \\mathrm{sgn}(W_i s)`.

    Neurons are visited in a fresh random order each sweep; a zero field leaves the spin
    unchanged. Each flip lowers :math:`E` or leaves it unchanged.

    Parameters
    ----------
    net
        The network to run, from :func:`hebbian`.
    cue
        ``(N,)`` starting state of ``-1`` and ``1``, for example a corrupted pattern.
    sweeps
        Number of passes over all ``N`` neurons.
    seed
        Seed of the visiting order.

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

    Parameters
    ----------
    N
        Number of neurons, at least 2.
    loads
        ``(L,)`` loads :math:`P / N` to test; each stores ``round(load * N)`` patterns, at
        least one.
    seed
        Seed of the patterns and the visiting orders.
    sweeps
        Passes over all neurons before the overlap is measured.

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


def _ags_load(y: float) -> float:
    """Load at which the zero-temperature mean-field equations have the solution ``y``."""
    root = math.erf(y) / y - 2.0 / math.sqrt(math.pi) * math.exp(-y * y)
    return 0.5 * root * root


def _ags_peak() -> float:
    """The ``y`` of the largest load, by golden-section search on a single-peaked function."""
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    lo, hi = 0.5, 4.0
    for _ in range(80):
        a, b = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
        if _ags_load(a) < _ags_load(b):
            lo = a
        else:
            hi = b
    return 0.5 * (lo + hi)


def critical_load() -> float:
    """The largest load :math:`\\alpha_c = P / N` at which a Hopfield network still recalls.

    The zero-temperature, replica-symmetric result of Amit, Gutfreund and Sompolinsky (1985)
    for random patterns and :math:`N \\to \\infty`; see :func:`ags_overlap`.

    Returns
    -------
    float
        :math:`\\alpha_c \\approx 0.138`.

    Examples
    --------
    >>> round(critical_load(), 3)
    0.138
    """
    return _ags_load(_ags_peak())


def ags_overlap(load: float) -> float:
    """Overlap between a stored pattern and the state recalled from it, in the large-N limit.

    The other stored patterns act as Gaussian noise of variance :math:`\\alpha r` on every
    neuron. With :math:`y = m / \\sqrt{2 \\alpha r}` the mean-field equations at zero
    temperature reduce to

    .. math::

        m = \\operatorname{erf}(y), \\qquad
        \\sqrt{2\\alpha} = \\frac{\\operatorname{erf}(y)}{y}
        - \\frac{2}{\\sqrt{\\pi}} e^{-y^2}.

    The recall solution is the larger root :math:`y`. It disappears at :func:`critical_load`,
    where :math:`m` drops from about 0.967 to zero.

    Parameters
    ----------
    load
        Patterns per neuron :math:`\\alpha = P / N`, positive.

    Returns
    -------
    float
        The overlap :math:`m` in ``[0, 1]``; ``0.0`` above the critical load.

    References
    ----------
    D. J. Amit, H. Gutfreund and H. Sompolinsky, "Storing infinite numbers of patterns in a
    spin-glass model of neural networks", *Physical Review Letters* 55, 1530 (1985).

    Examples
    --------
    >>> round(ags_overlap(0.1), 3), ags_overlap(0.2)
    (0.998, 0.0)
    """
    _validation.positive(load, "load")
    lo = _ags_peak()
    if load > _ags_load(lo):
        return 0.0
    hi = 2.0 * lo
    while _ags_load(hi) > load:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _ags_load(mid) > load:
            lo = mid
        else:
            hi = mid
    return math.erf(0.5 * (lo + hi))


def dense_recall(
    patterns: FloatArray, cue: FloatArray, degree: int = 3, sweeps: int = 5, seed: int = 0
) -> HopfieldRecall:
    """Asynchronous recall in a dense associative memory (Krotov and Hopfield, 2016).

    The energy :math:`E = -\\sum_\\mu (\\xi^\\mu \\cdot s)^n` rewards a close match to one
    pattern more than weak matches to many. Each neuron takes the sign with the lower energy,
    the others held fixed. ``degree=2`` is the classical network, with the same states as
    :func:`hopfield_recall`; the number of patterns that fit grows as :math:`N^{n-1}`.

    Parameters
    ----------
    patterns
        ``(P, N)`` stored patterns of ``-1`` and ``1``.
    cue
        ``(N,)`` starting state of ``-1`` and ``1``.
    degree
        The power :math:`n`, at least 2.
    sweeps
        Number of passes over all ``N`` neurons.
    seed
        Seed of the visiting order.

    Returns
    -------
    HopfieldRecall
        States and energies after each sweep, starting with the cue. The energies are those of
        the formula above, which differs from :func:`hopfield_energy` by a scale and a constant
        at ``degree=2``.

    Raises
    ------
    ValueError
        ``patterns`` or ``cue`` is not made of ``-1`` and ``1``, or their widths differ.

    References
    ----------
    D. Krotov and J. J. Hopfield, "Dense associative memory for pattern recognition",
    *NeurIPS* 29, 1172-1180 (2016).

    Examples
    --------
    >>> X = random_patterns(40, 50, 0)  # four fifths as many patterns as neurons
    >>> cue = X[0].copy()
    >>> cue[:5] *= -1
    >>> bool(np.all(dense_recall(X, cue, degree=3).final == X[0]))
    True
    """
    X = float_array(patterns, "patterns", 2)
    X = _spins(X, "patterns")
    s = _spins(cue, "cue").copy()
    if s.shape != (X.shape[1],):
        raise ValueError("cue must have one spin per neuron")
    _validation.integer(degree, "degree", 2)
    _validation.integer(sweeps, "sweeps", 1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    match = X @ s
    states, energies = [s.copy()], [-float(np.sum(match**degree))]
    for _ in range(sweeps):
        for i in rng.permutation(s.size):
            rest = match - X[:, i] * s[i]
            gain = float(np.sum((rest + X[:, i]) ** degree - (rest - X[:, i]) ** degree))
            if gain != 0.0:
                s[i] = np.sign(gain)
            match = rest + X[:, i] * s[i]
        states.append(s.copy())
        energies.append(-float(np.sum(match**degree)))
    return HopfieldRecall(states=np.array(states), energies=np.array(energies))


def modern_energy(X: FloatArray, xi: FloatArray, beta: float) -> float:
    """The modern Hopfield energy.

    .. math:: E(\\xi) = -\\beta^{-1}\\log\\sum_\\mu e^{\\beta x_\\mu^\\top \\xi}
              + \\tfrac12 \\xi^\\top\\xi

    Ramsauer et al. (2021), eq. 2, without the constant terms.

    Parameters
    ----------
    X
        ``(P, d)`` stored patterns, one per row.
    xi
        ``(d,)`` state, or query.
    beta
        Inverse temperature, positive; a large value picks out the nearest pattern.

    Returns
    -------
    float
        The energy of ``xi``, which :func:`modern_update` never raises.
    """
    z = beta * (X @ xi)
    m = np.max(z)
    return float(-(m + np.log(np.exp(z - m).sum())) / beta + 0.5 * xi @ xi)


def modern_update(X: FloatArray, xi: FloatArray, beta: float) -> FloatArray:
    """A modern Hopfield update, :math:`\\xi \\leftarrow X^\\top \\mathrm{softmax}(\\beta X \\xi)`.

    Ramsauer et al. (2021), eq. 3: attention with query :math:`\\xi`, keys and values the
    stored rows of ``X``, and inverse temperature :math:`\\beta`.

    Parameters
    ----------
    X
        ``(P, d)`` stored patterns, one per row.
    xi
        ``(d,)`` state, or query.
    beta
        Inverse temperature, positive; a large value picks out the nearest pattern.

    Returns
    -------
    numpy.ndarray
        ``(d,)`` new state, a convex combination of the stored patterns.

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

    Parameters
    ----------
    X
        ``(P, d)`` stored patterns, one per row.
    xi
        ``(d,)`` query, the starting state.
    beta
        Inverse temperature, positive; a large value picks out the nearest pattern.
    steps
        Number of updates.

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
