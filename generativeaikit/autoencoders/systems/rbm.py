"""Restricted Boltzmann machines and contrastive divergence.

Smolensky's harmonium (1986) drops the visible-visible and hidden-hidden links, so each
layer is conditionally factorial given the other. Hinton (2002) replaced the free phase
of Boltzmann learning by ``k`` steps of block Gibbs sampling started at the data
(contrastive divergence, CD-k); Tieleman (2008) kept the chains running across updates
(persistent CD). Summing out one layer in closed form makes the partition function
tractable whenever the smaller layer has about 20 units or fewer.

References
----------
Smolensky, P. (1986). Information processing in dynamical systems: foundations of harmony
theory. In *Parallel Distributed Processing*, vol. 1, ch. 6. MIT Press.

Hinton, G. E. (2002). Training products of experts by minimizing contrastive divergence.
*Neural Computation* 14, 1771-1800. doi:10.1162/089976602760128018

Tieleman, T. (2008). Training restricted Boltzmann machines using approximations to the
likelihood gradient. *ICML*, 1064-1071. doi:10.1145/1390156.1390290
"""

from __future__ import annotations

import numpy as np

from ... import _validation
from ...constants import DEFAULT_SEED
from ..core.base import RBM, FloatArray, RBMGradient, RBMTraining
from ..utils.data import all_binary_states
from ..utils.linalg import logsumexp, softplus
from .boltzmann import MAX_ENUMERATED_UNITS, _sigmoid

__all__ = [
    "init_rbm",
    "rbm_cd_gradient",
    "rbm_exact_gradient",
    "rbm_free_energy",
    "rbm_gibbs",
    "rbm_hidden_probabilities",
    "rbm_log_likelihood",
    "rbm_log_partition",
    "rbm_visible_probabilities",
    "train_rbm",
]


def init_rbm(
    n_visible: int,
    n_hidden: int,
    scale: float = 0.01,
    visible_bias: FloatArray | None = None,
    seed: int = DEFAULT_SEED,
) -> RBM:
    """An RBM with small Gaussian weights and zero hidden biases.

    Parameters
    ----------
    n_visible, n_hidden : int
        The layer sizes.
    scale : float
        The standard deviation of the initial weights (Hinton 2010 recommends 0.01).
    visible_bias : numpy.ndarray, optional
        Initial visible biases; zero by default.
    seed : int
        The seed of the initial weights.

    Returns
    -------
    RBM
        The initial machine.

    Examples
    --------
    >>> r = init_rbm(6, 3, seed=0)
    >>> r.n_visible, r.n_hidden
    (6, 3)
    """
    _validation.integer(n_visible, "n_visible", minimum=1)
    _validation.integer(n_hidden, "n_hidden", minimum=1)
    _validation.positive(scale, "scale")
    _validation.seed(seed)
    if visible_bias is None:
        visible_bias = np.zeros(n_visible)
    _validation.array(visible_bias, "visible_bias", shape=(n_visible,), kind="f")
    rng = np.random.default_rng(seed)
    return RBM(
        weights=rng.normal(0.0, scale, size=(n_visible, n_hidden)),
        visible_bias=visible_bias.astype(np.float64).copy(),
        hidden_bias=np.zeros(n_hidden),
    )


def _check(rbm: RBM, visible: FloatArray) -> None:
    _validation.array(visible, "visible", shape=(None, rbm.n_visible), kind="f")


def rbm_hidden_probabilities(rbm: RBM, visible: FloatArray) -> FloatArray:
    """:math:`p(h_j = 1 \\mid v) = \\sigma(c_j + \\sum_i v_i w_{ij})` for each row of ``visible``.

    Parameters
    ----------
    rbm : RBM
        The machine.
    visible : numpy.ndarray
        ``(n, n_visible)`` visible states.

    Returns
    -------
    numpy.ndarray
        ``(n, n_hidden)`` probabilities.

    Examples
    --------
    >>> import numpy as np
    >>> rbm_hidden_probabilities(init_rbm(2, 3, seed=0), np.zeros((1, 2)))
    array([[0.5, 0.5, 0.5]])
    """
    _check(rbm, visible)
    return _sigmoid(visible @ rbm.weights + rbm.hidden_bias)


def rbm_visible_probabilities(rbm: RBM, hidden: FloatArray) -> FloatArray:
    """:math:`p(v_i = 1 \\mid h) = \\sigma(b_i + \\sum_j w_{ij} h_j)` for each row of ``hidden``.

    Parameters
    ----------
    rbm : RBM
        The machine.
    hidden : numpy.ndarray
        ``(n, n_hidden)`` hidden states.

    Returns
    -------
    numpy.ndarray
        ``(n, n_visible)`` probabilities.

    Examples
    --------
    >>> import numpy as np
    >>> rbm_visible_probabilities(init_rbm(2, 3, seed=0), np.zeros((1, 3)))
    array([[0.5, 0.5]])
    """
    _validation.array(hidden, "hidden", shape=(None, rbm.n_hidden), kind="f")
    return _sigmoid(hidden @ rbm.weights.T + rbm.visible_bias)


def rbm_free_energy(rbm: RBM, visible: FloatArray) -> FloatArray:
    """The free energy :math:`F(v) = -b^\\top v - \\sum_j \\log(1 + e^{c_j + v^\\top W_{:j}})`.

    It satisfies :math:`p(v) = e^{-F(v)} / Z`: the hidden units are summed out exactly.

    Parameters
    ----------
    rbm : RBM
        The machine.
    visible : numpy.ndarray
        ``(n, n_visible)`` binary vectors.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` free energies in nats.

    Examples
    --------
    >>> import numpy as np
    >>> float(rbm_free_energy(init_rbm(2, 3, seed=0), np.zeros((1, 2)))[0])  # -3 log 2
    -2.0794415416798357
    """
    _check(rbm, visible)
    out: FloatArray = -visible @ rbm.visible_bias - softplus(
        visible @ rbm.weights + rbm.hidden_bias
    ).sum(axis=1)
    return out


def _hidden_free_energy(rbm: RBM, hidden: FloatArray) -> FloatArray:
    """The free energy with the visible units summed out instead."""
    out: FloatArray = -hidden @ rbm.hidden_bias - softplus(
        hidden @ rbm.weights.T + rbm.visible_bias
    ).sum(axis=1)
    return out


def _enumerate_hidden(rbm: RBM) -> bool:
    if min(rbm.n_visible, rbm.n_hidden) > MAX_ENUMERATED_UNITS:
        raise ValueError(f"exact enumeration needs a layer of at most {MAX_ENUMERATED_UNITS} units")
    return rbm.n_hidden <= rbm.n_visible


def rbm_log_partition(rbm: RBM) -> float:
    """The exact :math:`\\log Z`, summing out one layer and enumerating the smaller one.

    Parameters
    ----------
    rbm : RBM
        A machine whose smaller layer has at most 20 units.

    Returns
    -------
    float
        :math:`\\log Z` in nats.

    Examples
    --------
    >>> import numpy as np
    >>> bool(abs(rbm_log_partition(init_rbm(2, 3, seed=0)) - 5 * np.log(2)) < 1e-2)
    True
    """
    if _enumerate_hidden(rbm):
        return float(logsumexp(-_hidden_free_energy(rbm, all_binary_states(rbm.n_hidden))))
    return float(logsumexp(-rbm_free_energy(rbm, all_binary_states(rbm.n_visible))))


def rbm_log_likelihood(rbm: RBM, visible: FloatArray) -> FloatArray:
    """The exact :math:`\\log p(v) = -F(v) - \\log Z` of each row of ``visible``, in nats.

    Parameters
    ----------
    rbm : RBM
        A machine whose smaller layer has at most 20 units.
    visible : numpy.ndarray
        ``(n, n_visible)`` binary vectors.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` log-probabilities in nats.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.autoencoders.utils import all_binary_states
    >>> r = init_rbm(3, 2, scale=1.0, seed=0)
    >>> round(float(np.exp(rbm_log_likelihood(r, all_binary_states(3))).sum()), 12)
    1.0
    """
    out: FloatArray = -rbm_free_energy(rbm, visible) - rbm_log_partition(rbm)
    return out


def rbm_exact_gradient(rbm: RBM, visible: FloatArray) -> RBMGradient:
    """The exact gradient of the mean log-likelihood of ``visible``.

    :math:`\\partial \\langle \\log p(v)\\rangle / \\partial w_{ij} =
    \\langle v_i\\, p(h_j{=}1 \\mid v) \\rangle_\\text{data}
    - \\langle v_i h_j \\rangle_\\text{model}`,
    with the model term computed by enumerating the smaller layer.

    Parameters
    ----------
    rbm : RBM
        A machine whose smaller layer has at most 20 units.
    visible : numpy.ndarray
        ``(n, n_visible)`` binary data vectors.

    Returns
    -------
    RBMGradient
        The gradient of the weights and of both biases.

    Examples
    --------
    >>> import numpy as np
    >>> g = rbm_exact_gradient(init_rbm(2, 1, seed=0), np.ones((1, 2)))
    >>> bool((g.visible_bias > 0).all())
    True
    """
    _check(rbm, visible)
    ph = rbm_hidden_probabilities(rbm, visible)
    n = len(visible)
    if _enumerate_hidden(rbm):
        h = all_binary_states(rbm.n_hidden)
        logp = -_hidden_free_energy(rbm, h)
        p = np.exp(logp - logsumexp(logp))
        v_mean = rbm_visible_probabilities(rbm, h)
        model_w = (v_mean * p[:, None]).T @ h
        model_v, model_h = p @ v_mean, p @ h
    else:
        v = all_binary_states(rbm.n_visible)
        logp = -rbm_free_energy(rbm, v)
        p = np.exp(logp - logsumexp(logp))
        h_mean = rbm_hidden_probabilities(rbm, v)
        model_w = (v * p[:, None]).T @ h_mean
        model_v, model_h = p @ v, p @ h_mean
    return RBMGradient(
        weights=visible.T @ ph / n - model_w,
        visible_bias=visible.mean(axis=0) - model_v,
        hidden_bias=ph.mean(axis=0) - model_h,
    )


def rbm_gibbs(rbm: RBM, visible: FloatArray, k: int, seed: int = DEFAULT_SEED) -> FloatArray:
    """Run ``k`` steps of block Gibbs sampling :math:`v \\to h \\to v` from ``visible``.

    Parameters
    ----------
    rbm : RBM
        The machine to sample from.
    visible : numpy.ndarray
        ``(n, n_visible)`` starting states, one chain per row.
    k : int
        The number of Gibbs steps.
    seed : int
        The seed of the sampler.

    Returns
    -------
    numpy.ndarray
        ``(n, n_visible)`` the binary visible states after ``k`` steps.

    Examples
    --------
    >>> import numpy as np
    >>> rbm_gibbs(init_rbm(4, 2, seed=0), np.zeros((3, 4)), k=2, seed=0).shape
    (3, 4)
    """
    _check(rbm, visible)
    _validation.integer(k, "k", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    return _gibbs(rbm, visible, k, rng)


def _gibbs(rbm: RBM, v: FloatArray, k: int, rng: np.random.Generator) -> FloatArray:
    for _ in range(k):
        h = (rng.random((len(v), rbm.n_hidden)) < rbm_hidden_probabilities(rbm, v)).astype(
            np.float64
        )
        v = (rng.random(v.shape) < rbm_visible_probabilities(rbm, h)).astype(np.float64)
    return v


def rbm_cd_gradient(
    rbm: RBM,
    visible: FloatArray,
    k: int = 1,
    chains: FloatArray | None = None,
    seed: int = DEFAULT_SEED,
) -> tuple[RBMGradient, FloatArray]:
    """The CD-k (or, with ``chains``, persistent CD) estimate of the log-likelihood gradient.

    The negative phase runs ``k`` block Gibbs steps from ``visible`` (CD-k) or from the
    persistent ``chains`` (PCD) and uses the hidden probabilities, not samples, in both
    phases (Hinton 2010, *A practical guide to training RBMs*, UTML TR 2010-003).

    Parameters
    ----------
    rbm : RBM
        The machine.
    visible : numpy.ndarray
        ``(n, n_visible)`` a minibatch of data.
    k : int
        The number of Gibbs steps.
    chains : numpy.ndarray, optional
        ``(m, n_visible)`` persistent fantasy particles; by default the chains start from
        ``visible``.
    seed : int
        The seed of the sampler.

    Returns
    -------
    gradient : RBMGradient
        The estimated gradient of the weights and of both biases.
    negatives : numpy.ndarray
        The negative-phase visible states; pass them back as ``chains`` for PCD.

    Examples
    --------
    >>> import numpy as np
    >>> g, neg = rbm_cd_gradient(init_rbm(4, 2, seed=0), np.ones((5, 4)), k=1, seed=0)
    >>> g.weights.shape, neg.shape
    ((4, 2), (5, 4))
    """
    _check(rbm, visible)
    _validation.integer(k, "k", minimum=1)
    _validation.seed(seed)
    start = visible
    if chains is not None:
        _validation.array(chains, "chains", shape=(None, rbm.n_visible), kind="f")
        start = chains
    rng = np.random.default_rng(seed)
    neg = _gibbs(rbm, start, k, rng)
    ph_pos = rbm_hidden_probabilities(rbm, visible)
    ph_neg = rbm_hidden_probabilities(rbm, neg)
    grad = RBMGradient(
        weights=visible.T @ ph_pos / len(visible) - neg.T @ ph_neg / len(neg),
        visible_bias=visible.mean(axis=0) - neg.mean(axis=0),
        hidden_bias=ph_pos.mean(axis=0) - ph_neg.mean(axis=0),
    )
    return grad, neg


def train_rbm(
    rbm: RBM,
    data: FloatArray,
    steps: int,
    lr: float = 0.1,
    method: str = "cd",
    k: int = 1,
    batch_size: int = 32,
    n_chains: int = 64,
    momentum: float = 0.5,
    log_every: int = 50,
    seed: int = DEFAULT_SEED,
) -> RBMTraining:
    """Train an RBM by stochastic gradient ascent with momentum.

    Parameters
    ----------
    rbm : RBM
        The initial machine (left unchanged).
    data : numpy.ndarray
        ``(n, n_visible)`` binary training vectors.
    steps : int
        The number of minibatch updates.
    lr : float
        The learning rate.
    method : {"cd", "pcd", "exact"}
        CD-k, persistent CD with ``n_chains`` fantasy particles, or the exact gradient on
        each minibatch.
    k : int
        Gibbs steps per update.
    batch_size : int
        Minibatch size (sampled with replacement).
    n_chains : int
        The number of persistent chains of ``"pcd"``.
    momentum : float
        The momentum coefficient in ``[0, 1)``.
    log_every : int
        How often the exact training log-likelihood is recorded.
    seed : int
        The seed of the minibatches and the sampler.

    Returns
    -------
    RBMTraining
        The trained machine and its recorded log-likelihood.

    Examples
    --------
    >>> from generativeaikit.autoencoders.utils import bars_and_stripes
    >>> data = bars_and_stripes(3)
    >>> r = train_rbm(init_rbm(9, 4, seed=0), data, steps=300, lr=0.2, log_every=300)
    >>> bool(r.log_likelihood[-1] > r.log_likelihood[0])
    True
    """
    _validation.array(data, "data", shape=(None, rbm.n_visible), kind="f")
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    _validation.integer(batch_size, "batch_size", minimum=1)
    _validation.integer(n_chains, "n_chains", minimum=1)
    _validation.integer(log_every, "log_every", minimum=1)
    _validation.probability(momentum, "momentum")
    if momentum == 1:
        raise ValueError("momentum must be below 1")
    _validation.seed(seed)
    if method not in ("cd", "pcd", "exact"):
        raise ValueError("method must be 'cd', 'pcd' or 'exact'")
    rng = np.random.default_rng(seed)
    current = rbm
    chains = (rng.random((n_chains, rbm.n_visible)) < 0.5).astype(np.float64)
    velocity = [np.zeros_like(rbm.weights), np.zeros_like(rbm.visible_bias),
                np.zeros_like(rbm.hidden_bias)]  # fmt: skip
    logged_steps, logged = [], []
    for step in range(steps):
        if step % log_every == 0:
            logged_steps.append(step)
            logged.append(float(rbm_log_likelihood(current, data).mean()))
        batch = data[rng.integers(0, len(data), size=batch_size)]
        sub = int(rng.integers(0, 2**31))
        if method == "exact":
            grad = rbm_exact_gradient(current, batch)
        elif method == "cd":
            grad, _ = rbm_cd_gradient(current, batch, k=k, seed=sub)
        else:
            grad, chains = rbm_cd_gradient(current, batch, k=k, chains=chains, seed=sub)
        g = (grad.weights, grad.visible_bias, grad.hidden_bias)
        velocity = [momentum * vel + lr * gi for vel, gi in zip(velocity, g, strict=True)]
        current = RBM(
            weights=current.weights + velocity[0],
            visible_bias=current.visible_bias + velocity[1],
            hidden_bias=current.hidden_bias + velocity[2],
        )
    logged_steps.append(steps)
    logged.append(float(rbm_log_likelihood(current, data).mean()))
    return RBMTraining(
        rbm=current,
        steps=np.asarray(logged_steps, dtype=np.int64),
        log_likelihood=np.asarray(logged),
    )
