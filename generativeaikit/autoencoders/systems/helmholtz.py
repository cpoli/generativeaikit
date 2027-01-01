"""The Helmholtz machine and the wake-sleep algorithm.

A Helmholtz machine pairs a top-down sigmoid belief net (the generative model) with a
bottom-up recognition net. In the *wake* phase the recognition net infers hidden causes of
real data and the generative weights learn to reproduce them; in the *sleep* phase the
generative net dreams and the recognition weights learn to invert the dreams. Both updates
are the local delta rule. Hinton, Dayan, Frey and Neal (1995) showed that it discovers the
bars of the bars problem; the machines here are small enough that the model distribution,
and so :math:`\\mathrm{KL}(p_\\text{data} \\,\\|\\, p_\\text{model})`, is exact.

References
----------
Dayan, P., Hinton, G. E., Neal, R. M. and Zemel, R. S. (1995). The Helmholtz machine.
*Neural Computation* 7, 889-904. doi:10.1162/neco.1995.7.5.889

Hinton, G. E., Dayan, P., Frey, B. J. and Neal, R. M. (1995). The "wake-sleep" algorithm
for unsupervised neural networks. *Science* 268, 1158-1161. doi:10.1126/science.7761831
"""

from __future__ import annotations

import numpy as np

from ... import _validation
from ...constants import DEFAULT_SEED
from ..core.base import BarsDistribution, FloatArray, HelmholtzMachine, HelmholtzTraining
from ..utils.data import all_binary_states
from ..utils.linalg import logsumexp, softplus
from .boltzmann import MAX_ENUMERATED_UNITS, _sigmoid

__all__ = [
    "helmholtz_log_likelihood",
    "helmholtz_recognize",
    "helmholtz_sample",
    "init_helmholtz",
    "wake_sleep",
]


def init_helmholtz(
    sizes: tuple[int, ...], scale: float = 0.1, seed: int = DEFAULT_SEED
) -> HelmholtzMachine:
    """A Helmholtz machine with small random weights and zero biases.

    Parameters
    ----------
    sizes : tuple of int
        Layer sizes from the data up, at least two.
    scale : float
        The standard deviation of the initial weights.
    seed : int
        The random seed.

    Returns
    -------
    HelmholtzMachine
        The initial machine.

    Examples
    --------
    >>> init_helmholtz((16, 8, 1), seed=0).sizes
    (16, 8, 1)
    """
    if len(sizes) < 2:
        raise ValueError("sizes needs the data layer and at least one hidden layer")
    for s in sizes:
        _validation.integer(s, "sizes", minimum=1)
    _validation.positive(scale, "scale")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    pairs = list(zip(sizes[:-1], sizes[1:], strict=True))
    return HelmholtzMachine(
        generative_weights=tuple(scale * rng.standard_normal((a, b)) for a, b in pairs),
        generative_bias=tuple(np.zeros(a) for a, _ in pairs),
        top_bias=np.zeros(sizes[-1]),
        recognition_weights=tuple(scale * rng.standard_normal((b, a)) for a, b in pairs),
        recognition_bias=tuple(np.zeros(b) for _, b in pairs),
    )


def _log_bernoulli(x: FloatArray, logits: FloatArray) -> FloatArray:
    out: FloatArray = (x * logits - softplus(logits)).sum(axis=-1)
    return out


def helmholtz_log_likelihood(machine: HelmholtzMachine, visible: FloatArray) -> FloatArray:
    """The exact generative :math:`\\log p(v)` of each row, by enumerating the hidden layers.

    Parameters
    ----------
    machine : HelmholtzMachine
        A machine with at most 20 units in each hidden layer.
    visible : numpy.ndarray
        ``(n, sizes[0])`` binary vectors.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` log-probabilities in nats.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.autoencoders.utils import all_binary_states
    >>> m = init_helmholtz((3, 2, 1), scale=1.0, seed=0)
    >>> round(float(np.exp(helmholtz_log_likelihood(m, all_binary_states(3))).sum()), 12)
    1.0
    """
    sizes = machine.sizes
    _validation.array(visible, "visible", shape=(None, sizes[0]), kind="f")
    if max(sizes[1:]) > MAX_ENUMERATED_UNITS:
        raise ValueError(f"exact likelihoods need hidden layers of at most "
                         f"{MAX_ENUMERATED_UNITS} units")  # fmt: skip
    states = all_binary_states(sizes[-1])
    logp = _log_bernoulli(states, machine.top_bias)
    for layer in range(len(sizes) - 2, 0, -1):
        below = all_binary_states(sizes[layer])
        logits = states @ machine.generative_weights[layer].T + machine.generative_bias[layer]
        logp = logsumexp(logp[:, None] + _log_bernoulli(below[None], logits[:, None]), axis=0)
        states = below
    logits = states @ machine.generative_weights[0].T + machine.generative_bias[0]
    out: FloatArray = logsumexp(logp[None] + _log_bernoulli(visible[:, None], logits[None]), 1)
    return out


def helmholtz_sample(
    machine: HelmholtzMachine, n: int, seed: int = DEFAULT_SEED
) -> tuple[FloatArray, ...]:
    """Dream: an ancestral sample of every layer of the generative net, data layer first.

    Parameters
    ----------
    machine : HelmholtzMachine
        The machine to sample from.
    n : int
        The number of samples.
    seed : int
        The seed of the sampler.

    Returns
    -------
    tuple of numpy.ndarray
        One binary ``(n, sizes[l])`` array per layer ``l``, the data layer first.

    Examples
    --------
    >>> [s.shape for s in helmholtz_sample(init_helmholtz((4, 3, 1), seed=0), 2, seed=0)]
    [(2, 4), (2, 3), (2, 1)]
    """
    _validation.integer(n, "n", minimum=1)
    _validation.seed(seed)
    return _dream(machine, n, np.random.default_rng(seed))


def _dream(machine: HelmholtzMachine, n: int, rng: np.random.Generator) -> tuple[FloatArray, ...]:
    top = (rng.random((n, machine.top_bias.shape[0])) < _sigmoid(machine.top_bias)).astype(
        np.float64
    )
    layers = [top]
    for g, b in zip(reversed(machine.generative_weights), reversed(machine.generative_bias),
                    strict=True):  # fmt: skip
        p = _sigmoid(layers[0] @ g.T + b)
        layers.insert(0, (rng.random(p.shape) < p).astype(np.float64))
    return tuple(layers)


def helmholtz_recognize(
    machine: HelmholtzMachine, visible: FloatArray, seed: int = DEFAULT_SEED
) -> tuple[FloatArray, ...]:
    """A bottom-up sample of every layer from the recognition net, the data first.

    Parameters
    ----------
    machine : HelmholtzMachine
        The machine whose recognition net is used.
    visible : numpy.ndarray
        ``(n, sizes[0])`` binary vectors.
    seed : int
        The seed of the sampler.

    Returns
    -------
    tuple of numpy.ndarray
        One binary ``(n, sizes[l])`` array per layer ``l``; the first is ``visible``
        itself.

    Examples
    --------
    >>> import numpy as np
    >>> m = init_helmholtz((4, 3, 1), seed=0)
    >>> [s.shape for s in helmholtz_recognize(m, np.ones((2, 4)), seed=0)]
    [(2, 4), (2, 3), (2, 1)]
    """
    _validation.array(visible, "visible", shape=(None, machine.sizes[0]), kind="f")
    _validation.seed(seed)
    return _recognize(machine, visible, np.random.default_rng(seed))


def _recognize(
    machine: HelmholtzMachine, visible: FloatArray, rng: np.random.Generator
) -> tuple[FloatArray, ...]:
    layers = [visible]
    for r, b in zip(machine.recognition_weights, machine.recognition_bias, strict=True):
        p = _sigmoid(layers[-1] @ r.T + b)
        layers.append((rng.random(p.shape) < p).astype(np.float64))
    return tuple(layers)


def _log_joint(machine: HelmholtzMachine, layers: tuple[FloatArray, ...]) -> FloatArray:
    """:math:`\\log p(h_L) + \\sum_l \\log p(h_l \\mid h_{l+1})` of each row."""
    out = _log_bernoulli(layers[-1], machine.top_bias)
    for i, (g, b) in enumerate(zip(machine.generative_weights, machine.generative_bias,
                                   strict=True)):  # fmt: skip
        out = out + _log_bernoulli(layers[i], layers[i + 1] @ g.T + b)
    return out


def _log_recognition(machine: HelmholtzMachine, layers: tuple[FloatArray, ...]) -> FloatArray:
    """:math:`\\sum_l \\log q(h_{l+1} \\mid h_l)` of each row."""
    out = np.zeros(len(layers[0]))
    for i, (r, b) in enumerate(zip(machine.recognition_weights, machine.recognition_bias,
                                   strict=True)):  # fmt: skip
        out = out + _log_bernoulli(layers[i + 1], layers[i] @ r.T + b)
    return out


def _wake_gradient(
    machine: HelmholtzMachine, layers: tuple[FloatArray, ...]
) -> tuple[list[FloatArray], list[FloatArray], FloatArray]:
    """The delta rule: the gradient of the mean :func:`_log_joint` for fixed states."""
    n = len(layers[0])
    gw, gb = [], []
    for i, (g, b) in enumerate(zip(machine.generative_weights, machine.generative_bias,
                                   strict=True)):  # fmt: skip
        err = layers[i] - _sigmoid(layers[i + 1] @ g.T + b)
        gw.append(err.T @ layers[i + 1] / n)
        gb.append(err.mean(axis=0))
    gt: FloatArray = (layers[-1] - _sigmoid(machine.top_bias)).mean(axis=0)
    return gw, gb, gt


def _sleep_gradient(
    machine: HelmholtzMachine, layers: tuple[FloatArray, ...]
) -> tuple[list[FloatArray], list[FloatArray]]:
    """The delta rule: the gradient of the mean :func:`_log_recognition` for fixed states."""
    n = len(layers[0])
    gw, gb = [], []
    for i, (r, b) in enumerate(zip(machine.recognition_weights, machine.recognition_bias,
                                   strict=True)):  # fmt: skip
        err = layers[i + 1] - _sigmoid(layers[i] @ r.T + b)
        gw.append(err.T @ layers[i] / n)
        gb.append(err.mean(axis=0))
    return gw, gb


def _kl_bits(machine: HelmholtzMachine, target: BarsDistribution) -> float:
    logp = helmholtz_log_likelihood(machine, target.patterns)
    p = target.probabilities
    return float((p * (np.log(p) - logp)).sum() / np.log(2.0))


def wake_sleep(
    machine: HelmholtzMachine,
    data: FloatArray,
    steps: int,
    lr: float = 0.1,
    batch_size: int = 16,
    target: BarsDistribution | None = None,
    log_every: int = 100,
    seed: int = DEFAULT_SEED,
) -> HelmholtzTraining:
    """Train a Helmholtz machine with the wake-sleep algorithm.

    Each step makes one wake update on a minibatch of data and one sleep update on as many
    dreams; both are plain delta rules (Hinton et al. 1995, eqs. 3 and 4).

    Parameters
    ----------
    machine : HelmholtzMachine
        The initial machine (left unchanged).
    data : numpy.ndarray
        ``(n, sizes[0])`` binary training vectors.
    steps : int
        The number of wake-sleep steps.
    lr : float
        The learning rate of both phases.
    batch_size : int
        Data vectors (and dreams) per step.
    target : BarsDistribution, optional
        The exact data distribution, for the logged divergence; by default the empirical
        distribution of ``data``.
    log_every : int
        How often :math:`\\mathrm{KL}(p_\\text{data} \\,\\|\\, p_\\text{model})` is recorded.
    seed : int
        The random seed.

    Returns
    -------
    HelmholtzTraining
        The trained machine and its recorded divergence from the data, in bits.

    Examples
    --------
    >>> from generativeaikit.autoencoders.utils import bars, bars_distribution
    >>> m = init_helmholtz((9, 6, 1), seed=0)
    >>> r = wake_sleep(m, bars(500, size=3, seed=0), steps=300,
    ...                target=bars_distribution(3), log_every=300)
    >>> bool(r.kl_bits[-1] < r.kl_bits[0])
    True
    """
    _validation.array(data, "data", shape=(None, machine.sizes[0]), kind="f")
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    _validation.integer(batch_size, "batch_size", minimum=1)
    _validation.integer(log_every, "log_every", minimum=1)
    _validation.seed(seed)
    if target is None:
        patterns, counts = np.unique(data, axis=0, return_counts=True)
        target = BarsDistribution(patterns=patterns, probabilities=counts / counts.sum())
    rng = np.random.default_rng(seed)
    current = machine
    logged_steps, logged = [], []
    for step in range(steps):
        if step % log_every == 0:
            logged_steps.append(step)
            logged.append(_kl_bits(current, target))
        wake = _recognize(current, data[rng.integers(0, len(data), size=batch_size)], rng)
        gw, gb, gt = _wake_gradient(current, wake)
        dreams = _dream(current, batch_size, rng)
        rw, rb = _sleep_gradient(current, dreams)
        current = HelmholtzMachine(
            generative_weights=tuple(w + lr * d for w, d in
                                     zip(current.generative_weights, gw, strict=True)),
            generative_bias=tuple(b + lr * d for b, d in
                                  zip(current.generative_bias, gb, strict=True)),
            top_bias=current.top_bias + lr * gt,
            recognition_weights=tuple(w + lr * d for w, d in
                                      zip(current.recognition_weights, rw, strict=True)),
            recognition_bias=tuple(b + lr * d for b, d in
                                   zip(current.recognition_bias, rb, strict=True)),
        )  # fmt: skip
    logged_steps.append(steps)
    logged.append(_kl_bits(current, target))
    return HelmholtzTraining(
        machine=current,
        steps=np.asarray(logged_steps, dtype=np.int64),
        kl_bits=np.asarray(logged),
    )
