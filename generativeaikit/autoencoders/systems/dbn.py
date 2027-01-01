"""Deep belief nets: RBMs stacked greedily, one layer at a time.

Hinton, Osindero and Teh (2006) showed that if a second RBM starts as the transpose of the
first, the stack defines exactly the same distribution over the data, and its variational
bound is then tight; training the new layer can only raise that bound. Every quantity here
is computed exactly by enumerating the hidden layers, which stay small.

References
----------
Hinton, G. E., Osindero, S. and Teh, Y.-W. (2006). A fast learning algorithm for deep
belief nets. *Neural Computation* 18, 1527-1554. doi:10.1162/neco.2006.18.7.1527
"""

from __future__ import annotations

import numpy as np

from ... import _validation
from ...constants import DEFAULT_SEED
from ..core.base import DBN, RBM, DBNTraining, FloatArray, RBMTraining
from ..utils.data import all_binary_states
from ..utils.linalg import logsumexp, softplus
from .boltzmann import MAX_ENUMERATED_UNITS
from .rbm import (
    init_rbm,
    rbm_free_energy,
    rbm_gibbs,
    rbm_hidden_probabilities,
    rbm_log_partition,
    train_rbm,
)

__all__ = [
    "dbn_log_likelihood",
    "dbn_sample",
    "dbn_variational_bound",
    "greedy_pretrain",
    "transpose_rbm",
]


def transpose_rbm(rbm: RBM) -> RBM:
    """The same RBM with its layers swapped: weights :math:`W^\\top` and the biases exchanged.

    Parameters
    ----------
    rbm : RBM
        The machine to flip.

    Returns
    -------
    RBM
        An RBM whose visible units are the hidden units of ``rbm``, and the reverse;
        it defines the same joint distribution.

    Examples
    --------
    >>> transpose_rbm(init_rbm(5, 2, seed=0)).weights.shape
    (2, 5)
    """
    return RBM(rbm.weights.T.copy(), rbm.hidden_bias.copy(), rbm.visible_bias.copy())


def _log_bernoulli(x: FloatArray, logits: FloatArray) -> FloatArray:
    """:math:`\\sum_i \\log p(x_i)` for :math:`p(x_i = 1) = \\sigma(\\text{logit}_i)`, broadcast."""
    out: FloatArray = (x * logits - softplus(logits)).sum(axis=-1)
    return out


def _top_log_prior(dbn: DBN) -> tuple[FloatArray, FloatArray]:
    """All states of the layer below the top RBM and their exact log-probabilities."""
    top = dbn.layers[-1]
    states = all_binary_states(top.n_visible)
    return states, -rbm_free_energy(top, states) - rbm_log_partition(top)


def _first_hidden_log_prior(dbn: DBN) -> tuple[FloatArray, FloatArray]:
    """All states of the first hidden layer and their exact log-probabilities under the DBN."""
    for layer in dbn.layers[1:]:
        if layer.n_visible > MAX_ENUMERATED_UNITS:
            raise ValueError(f"exact DBN likelihoods need hidden layers of at most "
                             f"{MAX_ENUMERATED_UNITS} units")  # fmt: skip
    states, logp = _top_log_prior(dbn)
    for layer in reversed(dbn.layers[1:-1]):
        below = all_binary_states(layer.n_visible)
        logits = states @ layer.weights.T + layer.visible_bias  # (n_above, n_below_units)
        cond = _log_bernoulli(below[None, :, :], logits[:, None, :])  # (above, below)
        logp = logsumexp(logp[:, None] + cond, axis=0)
        states = below
    return states, logp


def _check(dbn: DBN, visible: FloatArray) -> None:
    if len(dbn.layers) < 2:
        raise ValueError("a DBN needs at least two layers; use the RBM functions for one")
    _validation.array(visible, "visible", shape=(None, dbn.layers[0].n_visible), kind="f")


def dbn_log_likelihood(dbn: DBN, visible: FloatArray) -> FloatArray:
    """The exact :math:`\\log p(v) = \\log \\sum_{h_1} p(h_1)\\, p(v \\mid h_1)` of each row.

    :math:`p(h_1)` comes from the top RBM passed down the directed layers, all enumerated.

    Parameters
    ----------
    dbn : DBN
        A network of at least two layers, with at most 20 units in each hidden
        layer.
    visible : numpy.ndarray
        ``(n, n_visible)`` binary vectors.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` log-probabilities in nats.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.autoencoders.systems.rbm import rbm_log_likelihood
    >>> r = init_rbm(4, 3, scale=1.0, seed=0)
    >>> v = np.eye(4)
    >>> np.allclose(dbn_log_likelihood(DBN((r, transpose_rbm(r))), v), rbm_log_likelihood(r, v))
    True
    """
    _check(dbn, visible)
    h1, log_prior = _first_hidden_log_prior(dbn)
    bottom = dbn.layers[0]
    logits = h1 @ bottom.weights.T + bottom.visible_bias  # (n_h1_states, n_visible)
    cond = _log_bernoulli(visible[:, None, :], logits[None, :, :])  # (n, n_h1_states)
    out: FloatArray = logsumexp(log_prior[None, :] + cond, axis=1)
    return out


def dbn_variational_bound(dbn: DBN, visible: FloatArray) -> FloatArray:
    """The bound of Hinton et al. (2006, eq. 8) with factorial recognition :math:`q(h_1 \\mid v)`.

    :math:`\\log p(v) \\ge \\sum_{h_1} q(h_1 \\mid v)\\,[\\log p(h_1) + \\log p(v \\mid h_1)]
    + H(q)`, with :math:`q(h_{1j} = 1 \\mid v) = \\sigma(c_j + v^\\top W_{:j})`, computed exactly.

    Parameters
    ----------
    dbn : DBN
        A network of at least two layers, with at most 20 units in each hidden
        layer.
    visible : numpy.ndarray
        ``(n, n_visible)`` binary vectors.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` lower bounds in nats, never above :func:`dbn_log_likelihood`.

    Examples
    --------
    >>> import numpy as np
    >>> r = init_rbm(4, 3, scale=1.0, seed=0)
    >>> d = DBN((r, init_rbm(3, 2, scale=1.0, seed=1)))
    >>> bool((dbn_variational_bound(d, np.eye(4)) <= dbn_log_likelihood(d, np.eye(4))).all())
    True
    """
    _check(dbn, visible)
    h1, log_prior = _first_hidden_log_prior(dbn)
    bottom = dbn.layers[0]
    q_logits = visible @ bottom.weights + bottom.hidden_bias  # (n, n_h1)
    log_q = _log_bernoulli(h1[None, :, :], q_logits[:, None, :])  # (n, states)
    logits = h1 @ bottom.weights.T + bottom.visible_bias
    cond = _log_bernoulli(visible[:, None, :], logits[None, :, :])
    q = np.exp(log_q)
    out: FloatArray = (q * (log_prior[None, :] + cond - log_q)).sum(axis=1)
    return out


def dbn_sample(dbn: DBN, n: int, gibbs_steps: int = 200, seed: int = DEFAULT_SEED) -> FloatArray:
    """Generate from a DBN: Gibbs sampling in the top RBM, then one top-down pass.

    Parameters
    ----------
    dbn : DBN
        A network of at least two layers.
    n : int
        The number of samples, each from its own chain.
    gibbs_steps : int
        Gibbs steps in the top RBM before the top-down pass.
    seed : int
        The seed of the sampler.

    Returns
    -------
    numpy.ndarray
        ``(n, n_visible)`` the probabilities :math:`p(v = 1 \\mid h_1)` of the final pass.

    Examples
    --------
    >>> r = init_rbm(4, 3, seed=0)
    >>> dbn_sample(DBN((r, transpose_rbm(r))), 2, gibbs_steps=5, seed=0).shape
    (2, 4)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(gibbs_steps, "gibbs_steps", minimum=1)
    _validation.seed(seed)
    if len(dbn.layers) < 2:
        raise ValueError("a DBN needs at least two layers; use the RBM functions for one")
    rng = np.random.default_rng(seed)
    top = dbn.layers[-1]
    start = (rng.random((n, top.n_visible)) < 0.5).astype(np.float64)
    h = rbm_gibbs(top, start, gibbs_steps, seed=int(rng.integers(0, 2**31)))
    for layer in reversed(dbn.layers[:-1]):
        p = 1.0 / (1.0 + np.exp(-(h @ layer.weights.T + layer.visible_bias)))
        h = (rng.random(p.shape) < p).astype(np.float64)
    out: FloatArray = p
    return out


def greedy_pretrain(
    data: FloatArray,
    hidden_sizes: tuple[int, ...],
    steps: int,
    lr: float = 0.1,
    method: str = "cd",
    k: int = 1,
    tied_init: bool = False,
    first: RBM | None = None,
    log_every: int = 100,
    seed: int = DEFAULT_SEED,
) -> DBNTraining:
    """Train a DBN greedily: each RBM models binary samples of the layer below's posterior.

    Parameters
    ----------
    data : numpy.ndarray
        ``(n, n_visible)`` binary data.
    hidden_sizes : tuple of int
        The width of each hidden layer, bottom first.
    steps : int
        Training steps per layer (see :func:`~generativeaikit.autoencoders.train_rbm`).
    lr : float
        The learning rate.
    method : {"cd", "pcd", "exact"}
        The gradient estimate, as in
        :func:`~generativeaikit.autoencoders.train_rbm`.
    k : int
        Gibbs steps per update.
    tied_init : bool
        Start each upper RBM as the transpose of the one below when the sizes allow
        (when ``hidden_sizes[l]`` equals the width two layers down), so the stack starts from the
        same distribution as before the layer was added.
    first : RBM, optional
        A trained bottom RBM to keep as it is; only the layers above are trained.
    log_every : int
        How often each RBM's exact log-likelihood of its own data is recorded.
    seed : int
        The seed of training and of the upward samples.

    Returns
    -------
    DBNTraining
        The trained network and the training record of each layer.

    Examples
    --------
    >>> from generativeaikit.autoencoders.utils import bars_and_stripes
    >>> r = greedy_pretrain(bars_and_stripes(3), (6, 4), steps=20, log_every=20)
    >>> [layer.weights.shape for layer in r.dbn.layers]
    [(9, 6), (6, 4)]
    """
    _validation.array(data, "data", ndim=2, kind="f")
    if len(hidden_sizes) < 1:
        raise ValueError("hidden_sizes must not be empty")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    sizes = (data.shape[1], *hidden_sizes)
    layers: list[RBM] = []
    curves: list[RBMTraining] = []
    x = data
    for i, n_hidden in enumerate(hidden_sizes):
        if i == 0 and first is not None:
            if first.weights.shape != (sizes[0], n_hidden):
                raise ValueError("first must map the data to hidden_sizes[0] units")
            trained = first
        else:
            sub = int(rng.integers(0, 2**31))
            if tied_init and i > 0 and n_hidden == sizes[i - 1]:
                start = transpose_rbm(layers[-1])
            else:
                start = init_rbm(sizes[i], n_hidden, seed=sub)
            result = train_rbm(start, x, steps, lr=lr, method=method, k=k,
                               log_every=log_every, seed=sub)  # fmt: skip
            curves.append(result)
            trained = result.rbm
        layers.append(trained)
        p = rbm_hidden_probabilities(trained, x)
        x = (rng.random(p.shape) < p).astype(np.float64)
    return DBNTraining(dbn=DBN(tuple(layers)), layer_curves=tuple(curves))
