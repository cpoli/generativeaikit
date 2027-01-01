"""Boltzmann machines: binary stochastic units with symmetric couplings.

Ackley, Hinton and Sejnowski (1985) gave a learning rule that needs only two kinds of
pairwise statistics: with the visible units clamped to the data and with the machine
running freely. Here the machine is small enough that both are computed exactly by
enumerating every joint state, and Gibbs sampling is checked against that enumeration.

References
----------
Ackley, D. H., Hinton, G. E. and Sejnowski, T. J. (1985). A learning algorithm for
Boltzmann machines. *Cognitive Science* 9, 147-169. doi:10.1207/s15516709cog0901_7
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ... import _validation
from ...constants import DEFAULT_SEED
from ..core.base import BoltzmannMachine, BoltzmannTraining, FloatArray
from ..utils.data import all_binary_states
from ..utils.linalg import logsumexp

__all__ = [
    "MAX_ENUMERATED_UNITS",
    "boltzmann_energy",
    "boltzmann_gradient",
    "boltzmann_log_likelihood",
    "boltzmann_log_partition",
    "boltzmann_machine",
    "conditional_marginals",
    "encoder_mask",
    "gibbs_sample",
    "train_boltzmann",
]

MAX_ENUMERATED_UNITS = 20
"""int: The largest machine whose states are enumerated exactly (about a million)."""


def _sigmoid(x: FloatArray) -> FloatArray:
    out: FloatArray = 0.5 * (1.0 + np.tanh(0.5 * x))
    return out


def encoder_mask(n: int = 4, n_hidden: int = 2) -> npt.NDArray[np.bool_]:
    """The connectivity of the ``n``-``n_hidden``-``n`` encoder of Ackley et al. (1985).

    Units are ordered ``V1`` (``n``), ``V2`` (``n``), then the hidden units. Each visible
    group is connected within itself and to every hidden unit, the hidden units are
    connected to each other, and there are no ``V1``-``V2`` links: everything ``V2``
    learns about ``V1`` must pass through the hidden bottleneck.

    Parameters
    ----------
    n : int
        The size of each visible group, at least 2.
    n_hidden : int
        The number of hidden units, at least 1.

    Returns
    -------
    numpy.ndarray
        Symmetric boolean ``(2 n + n_hidden, 2 n + n_hidden)`` matrix, true where
        two units are connected; pass it as ``mask`` to :func:`boltzmann_machine`.

    Examples
    --------
    >>> encoder_mask(2, 1).astype(int)
    array([[0, 1, 0, 0, 1],
           [1, 0, 0, 0, 1],
           [0, 0, 0, 1, 1],
           [0, 0, 1, 0, 1],
           [1, 1, 1, 1, 0]])
    """
    _validation.integer(n, "n", minimum=2)
    _validation.integer(n_hidden, "n_hidden", minimum=1)
    group = np.repeat([0, 1, 2], [n, n, n_hidden])
    mask: npt.NDArray[np.bool_] = (
        (group[:, None] == group[None, :]) | (group[:, None] == 2) | (group[None, :] == 2)
    )
    np.fill_diagonal(mask, False)
    return mask


def boltzmann_machine(
    n_visible: int,
    n_hidden: int,
    mask: npt.NDArray[np.bool_] | None = None,
    scale: float = 0.1,
    seed: int = DEFAULT_SEED,
) -> BoltzmannMachine:
    """A Boltzmann machine with small random symmetric couplings and zero biases.

    Parameters
    ----------
    n_visible, n_hidden : int
        The unit counts; the visible units come first.
    mask : numpy.ndarray, optional
        Symmetric boolean connectivity with a false diagonal; fully connected by default.
    scale : float
        The standard deviation of the initial couplings.
    seed : int
        The seed of the initial couplings.

    Returns
    -------
    BoltzmannMachine
        The initial machine.

    Examples
    --------
    >>> m = boltzmann_machine(3, 1, seed=0)
    >>> m.n_units, bool((m.weights == m.weights.T).all()), float(m.weights[0, 0])
    (4, True, 0.0)
    """
    _validation.integer(n_visible, "n_visible", minimum=1)
    _validation.integer(n_hidden, "n_hidden", minimum=0)
    _validation.positive(scale, "scale")
    _validation.seed(seed)
    n = n_visible + n_hidden
    if mask is None:
        mask = ~np.eye(n, dtype=bool)
    _validation.array(mask, "mask", shape=(n, n), kind="b")
    if not (mask == mask.T).all() or mask.diagonal().any():
        raise ValueError("mask must be symmetric with a false diagonal")
    rng = np.random.default_rng(seed)
    w = np.triu(rng.normal(0.0, scale, size=(n, n)), 1)
    w = (w + w.T) * mask
    return BoltzmannMachine(weights=w, bias=np.zeros(n), n_visible=n_visible, mask=mask.copy())


def boltzmann_energy(machine: BoltzmannMachine, states: FloatArray) -> FloatArray:
    """The energy :math:`E(s) = -\\tfrac12 s^\\top W s - b^\\top s` of each row of ``states``.

    Parameters
    ----------
    machine : BoltzmannMachine
        The machine.
    states : numpy.ndarray
        ``(m, n_units)`` binary states, visible units first.

    Returns
    -------
    numpy.ndarray
        ``(m,)`` energies.

    Examples
    --------
    >>> import numpy as np
    >>> m = BoltzmannMachine(np.array([[0.0, 2.0], [2.0, 0.0]]), np.array([1.0, 0.0]), 1,
    ...                      np.array([[False, True], [True, False]]))
    >>> boltzmann_energy(m, np.array([[1.0, 1.0], [1.0, 0.0]]))
    array([-3., -1.])
    """
    _validation.array(states, "states", shape=(None, machine.n_units), kind="f")
    out: FloatArray = -0.5 * np.einsum("ni,ij,nj->n", states, machine.weights, states)
    result: FloatArray = out - states @ machine.bias
    return result


def _check_size(machine: BoltzmannMachine) -> None:
    if machine.n_units > MAX_ENUMERATED_UNITS:
        raise ValueError(f"exact enumeration needs at most {MAX_ENUMERATED_UNITS} units")


def boltzmann_log_partition(machine: BoltzmannMachine) -> float:
    """The exact :math:`\\log Z = \\log \\sum_s e^{-E(s)}` by enumerating all states.

    Parameters
    ----------
    machine : BoltzmannMachine
        A machine of at most 20 units.

    Returns
    -------
    float
        :math:`\\log Z` in nats.

    Examples
    --------
    >>> import numpy as np
    >>> m = boltzmann_machine(2, 0, seed=0)
    >>> w = float(m.weights[0, 1])
    >>> bool(abs(boltzmann_log_partition(m) - np.log(3 + np.exp(w))) < 1e-12)
    True
    """
    _check_size(machine)
    return float(logsumexp(-boltzmann_energy(machine, all_binary_states(machine.n_units))))


def _joint_table(machine: BoltzmannMachine, visible: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The states ``(n_data, 2**n_hidden, n_units)`` with ``visible`` clamped and their energies."""
    hidden = all_binary_states(machine.n_units - machine.n_visible)
    n, m = len(visible), len(hidden)
    states = np.concatenate(
        [
            np.repeat(visible[:, None, :], m, axis=1),
            np.broadcast_to(hidden, (n, m, hidden.shape[1])),
        ],
        axis=2,
    )
    energy = boltzmann_energy(machine, states.reshape(n * m, -1)).reshape(n, m)
    return states, energy


def _check_visible(machine: BoltzmannMachine, visible: FloatArray) -> None:
    _validation.array(visible, "visible", shape=(None, machine.n_visible), kind="f")
    _check_size(machine)


def boltzmann_log_likelihood(machine: BoltzmannMachine, visible: FloatArray) -> FloatArray:
    """The exact :math:`\\log p(v) = \\log \\sum_h e^{-E(v, h)} - \\log Z` of each row.

    Parameters
    ----------
    machine : BoltzmannMachine
        A machine of at most 20 units.
    visible : numpy.ndarray
        ``(n, n_visible)`` binary vectors.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` log-probabilities in nats.

    Examples
    --------
    >>> import numpy as np
    >>> m = boltzmann_machine(2, 1, seed=0)
    >>> v = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    >>> round(float(np.exp(boltzmann_log_likelihood(m, v)).sum()), 12)
    1.0
    """
    _check_visible(machine, visible)
    _, energy = _joint_table(machine, visible)
    out: FloatArray = logsumexp(-energy, axis=1) - boltzmann_log_partition(machine)
    return out


def _second_moments(states: FloatArray, weights: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Weighted :math:`\\langle s s^\\top \\rangle` and :math:`\\langle s \\rangle`."""
    return np.einsum("k,ki,kj->ij", weights, states, states), weights @ states


def boltzmann_gradient(
    machine: BoltzmannMachine, visible: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """The exact gradient of the mean log-likelihood: clamped minus free statistics.

    :math:`\\partial \\langle \\log p(v) \\rangle / \\partial w_{ij} =
    \\langle s_i s_j \\rangle_\\text{clamped} - \\langle s_i s_j \\rangle_\\text{free}`,
    where ``w_ij`` is the shared value of the symmetric pair (Ackley et al. 1985, eq. 9).

    Parameters
    ----------
    machine : BoltzmannMachine
        A machine of at most 20 units.
    visible : numpy.ndarray
        ``(m, n_visible)`` binary data vectors.

    Returns
    -------
    weights : numpy.ndarray
        ``(n_units, n_units)`` symmetric, zero where the mask is false.
    bias : numpy.ndarray
        ``(n_units,)`` the gradient of the biases.

    Examples
    --------
    >>> import numpy as np
    >>> m = boltzmann_machine(2, 0, seed=0)
    >>> gw, gb = boltzmann_gradient(m, np.array([[1.0, 1.0]]))
    >>> bool((gw == gw.T).all()), bool((gb > 0).all())
    (True, True)
    """
    _check_visible(machine, visible)
    states, energy = _joint_table(machine, visible)
    post = np.exp(-energy - logsumexp(-energy, axis=1)[:, None]) / len(visible)
    clamped_ss, clamped_s = _second_moments(states.reshape(-1, machine.n_units), post.ravel())
    every = all_binary_states(machine.n_units)
    free_e = -boltzmann_energy(machine, every)
    free_ss, free_s = _second_moments(every, np.exp(free_e - logsumexp(free_e)))
    return (clamped_ss - free_ss) * machine.mask, clamped_s - free_s


def gibbs_sample(
    machine: BoltzmannMachine,
    n_samples: int,
    sweeps: int,
    temperatures: FloatArray | None = None,
    clamp: FloatArray | None = None,
    seed: int = DEFAULT_SEED,
) -> FloatArray:
    """Run sequential Gibbs sweeps, optionally annealed and with the visible units clamped.

    Each unit in turn becomes 1 with probability
    :math:`\\sigma\\big((\\sum_j w_{ij} s_j + b_i) / T\\big)`.

    Parameters
    ----------
    machine : BoltzmannMachine
        The machine to sample from.
    n_samples : int
        The number of independent chains.
    sweeps : int
        The number of sweeps through all free units.
    temperatures : numpy.ndarray, optional
        ``(sweeps,)`` an annealing schedule; ``T = 1`` throughout by default.
    clamp : numpy.ndarray, optional
        ``(n_samples, n_visible)`` visible values held fixed while the hidden units sample.
    seed : int
        The seed of the initial states and of every update.

    Returns
    -------
    numpy.ndarray
        ``(n_samples, n_units)`` the final states.

    Examples
    --------
    >>> gibbs_sample(boltzmann_machine(3, 2, seed=0), 4, 5, seed=0).shape
    (4, 5)
    """
    _validation.integer(n_samples, "n_samples", minimum=1)
    _validation.integer(sweeps, "sweeps", minimum=1)
    _validation.seed(seed)
    if temperatures is None:
        temperatures = np.ones(sweeps)
    _validation.array(temperatures, "temperatures", shape=(sweeps,), kind="f")
    if (temperatures <= 0).any():
        raise ValueError("temperatures must be positive")
    rng = np.random.default_rng(seed)
    s = (rng.random((n_samples, machine.n_units)) < 0.5).astype(np.float64)
    free = np.arange(machine.n_units)
    if clamp is not None:
        _validation.array(clamp, "clamp", shape=(n_samples, machine.n_visible), kind="f")
        s[:, : machine.n_visible] = clamp
        free = free[machine.n_visible :]
    for t in temperatures:
        for i in free:
            field = s @ machine.weights[:, i] + machine.bias[i]
            s[:, i] = rng.random(n_samples) < _sigmoid(field / t)
    return s


def conditional_marginals(
    machine: BoltzmannMachine, visible: FloatArray, known: npt.NDArray[np.bool_]
) -> FloatArray:
    """Exact :math:`p(v_i = 1 \\mid v_\\text{known})` for every visible unit: pattern completion.

    Parameters
    ----------
    machine : BoltzmannMachine
        A machine of at most 20 units.
    visible : numpy.ndarray
        ``(n, n_visible)``; only the entries where ``known`` is true are read.
    known : numpy.ndarray
        ``(n_visible,)`` boolean: the clamped visible units.

    Returns
    -------
    numpy.ndarray
        ``(n, n_visible)`` marginals; the known entries equal the clamped values.

    Examples
    --------
    >>> import numpy as np
    >>> m = boltzmann_machine(2, 1, seed=0)
    >>> p = conditional_marginals(m, np.array([[1.0, 0.0]]), np.array([True, False]))
    >>> float(p[0, 0]), bool(0 < p[0, 1] < 1)
    (1.0, True)
    """
    _check_visible(machine, visible)
    _validation.array(known, "known", shape=(machine.n_visible,), kind="b")
    every = all_binary_states(machine.n_units)
    vis = every[:, : machine.n_visible]
    agree = (vis[None, :, known] == visible[:, None, known]).all(axis=2)
    log_w = np.where(agree, -boltzmann_energy(machine, every)[None, :], -np.inf)
    w = np.exp(log_w - logsumexp(log_w, axis=1)[:, None])
    out: FloatArray = w @ vis
    return out


def train_boltzmann(
    machine: BoltzmannMachine,
    data: FloatArray,
    steps: int,
    lr: float = 0.5,
    method: str = "exact",
    sweeps: int = 10,
    n_samples: int = 200,
    log_every: int = 10,
    seed: int = DEFAULT_SEED,
) -> BoltzmannTraining:
    """Gradient ascent on the log-likelihood of ``data`` with the Boltzmann learning rule.

    Parameters
    ----------
    machine : BoltzmannMachine
        The initial machine (left unchanged).
    data : numpy.ndarray
        ``(n, n_visible)`` binary training vectors.
    steps : int
        The number of full-batch updates.
    lr : float
        The learning rate.
    method : {"exact", "gibbs"}
        ``"exact"`` enumerates both phases; ``"gibbs"`` estimates them as in the 1985 paper,
        with ``sweeps`` Gibbs sweeps per phase and ``n_samples`` free-running chains.
    sweeps, n_samples : int
        The sampling budget of ``"gibbs"``.
    log_every : int
        How often the exact log-likelihood is recorded.
    seed : int
        The seed of the sampler.

    Returns
    -------
    BoltzmannTraining
        The trained machine and its recorded log-likelihood.

    Examples
    --------
    >>> import numpy as np
    >>> data = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    >>> r = train_boltzmann(boltzmann_machine(3, 1, seed=0), data, steps=20, log_every=10)
    >>> bool(r.log_likelihood[-1] > r.log_likelihood[0])
    True
    """
    _validation.array(data, "data", shape=(None, machine.n_visible), kind="f")
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    _validation.integer(log_every, "log_every", minimum=1)
    _validation.integer(sweeps, "sweeps", minimum=1)
    _validation.integer(n_samples, "n_samples", minimum=1)
    _validation.seed(seed)
    if method not in ("exact", "gibbs"):
        raise ValueError("method must be 'exact' or 'gibbs'")
    rng = np.random.default_rng(seed)
    w, b = machine.weights.copy(), machine.bias.copy()
    logged_steps, logged = [], []
    for step in range(steps):
        current = BoltzmannMachine(w, b, machine.n_visible, machine.mask)
        if step % log_every == 0:
            logged_steps.append(step)
            logged.append(float(boltzmann_log_likelihood(current, data).mean()))
        if method == "exact":
            gw, gb = boltzmann_gradient(current, data)
        else:
            seeds = rng.integers(0, 2**31, size=2)
            clamped = gibbs_sample(current, len(data), sweeps, clamp=data, seed=int(seeds[0]))
            free = gibbs_sample(current, n_samples, sweeps, seed=int(seeds[1]))
            gw = (clamped.T @ clamped / len(data) - free.T @ free / n_samples) * machine.mask
            gb = clamped.mean(axis=0) - free.mean(axis=0)
        w, b = w + lr * gw, b + lr * gb
    current = BoltzmannMachine(w, b, machine.n_visible, machine.mask)
    logged_steps.append(steps)
    logged.append(float(boltzmann_log_likelihood(current, data).mean()))
    return BoltzmannTraining(
        machine=current,
        steps=np.asarray(logged_steps, dtype=np.int64),
        log_likelihood=np.asarray(logged),
    )
