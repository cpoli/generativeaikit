"""What a discriminator measures: f-divergences (f-GAN) and the Wasserstein distance.

**f-GAN** (Nowozin, Cseke and Tomioka 2016). For convex ``f`` with ``f(1) = 0``,
``D_f(P || Q) = E_Q f(p / q)``, and Fenchel duality ``f(u) = sup_t (t u - f*(t))``
gives the variational lower bound of Nguyen, Wainwright and Jordan (2010):

.. math::

    D_f(P \\| Q) \\ge \\sup_T \\; \\mathbb{E}_P[T(x)] - \\mathbb{E}_Q[f^*(T(x))],

tight at ``T* = f'(p / q)``. A network outputs ``V(x)`` and an output activation
``T = g_f(V)`` keeps ``T`` in the domain of ``f*`` (Nowozin et al. 2016, Table 2). The
``"gan"`` row is the original GAN objective, ``2 JS - log 4``.

**Wasserstein** (Arjovsky, Chintala and Bottou 2017). By Kantorovich-Rubinstein duality,
``W_1(P, Q) = sup_{|f|_L <= 1} E_P f - E_Q f``; a critic with weight clipping or a
gradient penalty (Gulrajani et al. 2017) approximates the supremum. On two parallel
segments (Example 1) ``W_1 = |theta|`` is continuous while JS, KL and total variation
jump.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.adversarial.core.base import DivergenceEstimate, ParallelLines
from generativeaikit.adversarial.systems.gan import _distributions
from generativeaikit.adversarial.systems.losses import softplus
from generativeaikit.adversarial.systems.networks import Critic, gradient_penalty
from generativeaikit.constants import DEFAULT_SEED

__all__ = [
    "CONSTRAINTS",
    "F_DIVERGENCES",
    "conjugate",
    "estimate_divergence",
    "estimate_wasserstein",
    "f_divergence",
    "f_generator",
    "inverse_activation",
    "output_activation",
    "parallel_lines",
    "variational_bound",
    "wasserstein_1d",
]

Array = npt.NDArray[np.float64]
Sampler = Callable[[np.random.Generator, int], Array]

F_DIVERGENCES = ("kl", "reverse_kl", "pearson", "hellinger", "jensen_shannon", "gan")
"""tuple of str: The f-divergences of Nowozin et al. (2016), Table 2."""

CONSTRAINTS = ("gradient_penalty", "weight_clip")
"""tuple of str: Ways to keep a Wasserstein critic Lipschitz."""

_LOG2 = float(np.log(2))


def _check(name: str) -> None:
    if name not in F_DIVERGENCES:
        raise ValueError(f"divergence must be one of {F_DIVERGENCES}, not {name!r}")


def f_generator(u: Array, name: str) -> Array:
    """The convex generator ``f(u)`` of each divergence, for ``u > 0``.

    Parameters
    ----------
    u : ndarray
        Density ratios ``p / q``, all positive, of any shape.
    name : str
        One of :data:`F_DIVERGENCES`.

    Returns
    -------
    ndarray
        ``f(u)`` elementwise, in the shape of ``u``.

    Examples
    --------
    >>> import numpy as np
    >>> [float(f_generator(np.array([1.0]), n)[0]) for n in ("kl", "pearson", "gan")]
    [0.0, 0.0, -1.3862943611198906]
    """
    _check(name)
    u = np.asarray(u, dtype=float)
    table: dict[str, Callable[[], Array]] = {
        "kl": lambda: u * np.log(u),
        "reverse_kl": lambda: -np.log(u),
        "pearson": lambda: (u - 1) ** 2,
        "hellinger": lambda: (np.sqrt(u) - 1) ** 2,
        "jensen_shannon": lambda: 0.5 * (u * np.log(u) - (u + 1) * np.log((u + 1) / 2)),
        "gan": lambda: u * np.log(u) - (u + 1) * np.log(u + 1),
    }
    return np.asarray(table[name]())


def conjugate(t: Array, name: str) -> Array:
    """The Fenchel conjugate ``f*(t) = sup_u (t u - f(u))``, on its domain.

    Parameters
    ----------
    t : ndarray
        Points in the domain of ``f*``, of any shape: any real for ``"kl"`` and ``"pearson"``, below
        0 for ``"reverse_kl"`` and ``"gan"``, below 1 for ``"hellinger"`` and below ``log(2) / 2``
        for ``"jensen_shannon"``.
    name : str
        One of :data:`F_DIVERGENCES`.

    Returns
    -------
    ndarray
        ``f*(t)`` elementwise, in the shape of ``t``.

    Examples
    --------
    >>> import numpy as np
    >>> float(conjugate(np.array([1.0]), "kl")[0])
    1.0
    """
    _check(name)
    t = np.asarray(t, dtype=float)
    table: dict[str, Callable[[], Array]] = {
        "kl": lambda: np.exp(t - 1),
        "reverse_kl": lambda: -1 - np.log(-t),
        "pearson": lambda: t**2 / 4 + t,
        "hellinger": lambda: t / (1 - t),
        "jensen_shannon": lambda: -0.5 * np.log(2 - np.exp(2 * t)),
        "gan": lambda: -np.log(-np.expm1(t)),
    }
    return np.asarray(table[name]())


def output_activation(v: Array, name: str) -> Array:
    """``g_f(v)``, mapping a network output into the domain of ``f*``.

    Parameters
    ----------
    v : ndarray
        Unconstrained network outputs, of any shape.
    name : str
        One of :data:`F_DIVERGENCES`.

    Returns
    -------
    ndarray
        ``g_f(v)`` elementwise, in the shape of ``v``: valid arguments of :func:`conjugate`.

    Examples
    --------
    >>> import numpy as np
    >>> bool(np.isclose(output_activation(np.array([0.0]), "gan")[0], -np.log(2)))
    True
    """
    _check(name)
    v = np.asarray(v, dtype=float)
    table: dict[str, Callable[[], Array]] = {
        "kl": lambda: v,
        "reverse_kl": lambda: -np.exp(-v),
        "pearson": lambda: v,
        "hellinger": lambda: 1 - np.exp(-v),
        "jensen_shannon": lambda: 0.5 * (_LOG2 - np.logaddexp(0, -v)),
        "gan": lambda: -np.logaddexp(0, -v),
    }
    return np.asarray(table[name]())


def inverse_activation(t: Array, name: str) -> Array:
    """The inverse of :func:`output_activation`: the ``v`` with ``g_f(v) = t``.

    Parameters
    ----------
    t : ndarray
        Points in the domain of ``f*``, as for :func:`conjugate`.
    name : str
        One of :data:`F_DIVERGENCES`.

    Returns
    -------
    ndarray
        The network outputs ``v``, in the shape of ``t``.

    Examples
    --------
    >>> import numpy as np
    >>> float(inverse_activation(output_activation(np.array([0.7]), "hellinger"), "hellinger")[0])
    0.7
    """
    _check(name)
    t = np.asarray(t, dtype=float)
    table: dict[str, Callable[[], Array]] = {
        "kl": lambda: t,
        "reverse_kl": lambda: -np.log(-t),
        "pearson": lambda: t,
        "hellinger": lambda: -np.log(1 - t),
        "jensen_shannon": lambda: -np.log(2 * np.exp(-2 * t) - 1),
        "gan": lambda: -np.log(np.expm1(-t)),
    }
    return np.asarray(table[name]())


def f_divergence(p: npt.ArrayLike, q: npt.ArrayLike, name: str) -> float:
    """``D_f(P || Q) = sum_x q(x) f(p(x) / q(x))`` for strictly positive distributions.

    Parameters
    ----------
    p, q : array_like
        ``(n,)`` probability vectors with positive entries that sum to 1.
    name : str
        One of :data:`F_DIVERGENCES`.

    Returns
    -------
    float
        The divergence in nats where ``f`` has a logarithm. It is 0 for ``p = q``, except for
        ``"gan"``, whose minimum is ``-log 4``.

    Examples
    --------
    >>> round(f_divergence([0.5, 0.5], [0.25, 0.75], "kl"), 6)
    0.143841
    """
    _check(name)
    p_arr, q_arr = _distributions(p, q)
    return float(np.sum(q_arr * f_generator(p_arr / q_arr, name)))


def variational_bound(v_p: nn.Tensor, v_q: nn.Tensor, name: str) -> nn.Tensor:
    """``E_P[g_f(V)] - E_Q[f*(g_f(V))]`` as a differentiable scalar.

    Each pair ``f*(g_f(v))`` is simplified to a stable expression, e.g. ``softplus(v)``
    for the GAN row and ``exp(v) - 1`` for squared Hellinger.

    Parameters
    ----------
    v_p, v_q : ~generativeaikit.neural.Tensor
        Raw network outputs on samples of ``P`` and ``Q``.
    name : str
        One of :data:`F_DIVERGENCES`.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        A scalar, at most ``D_f(P || Q)`` in expectation; maximize it over the network.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> zero = nn.Tensor(np.zeros(3))
    >>> round(variational_bound(zero, zero, "jensen_shannon").item(), 12)
    0.0
    """
    _check(name)
    if name == "kl":
        return nn.mean(v_p) - nn.mean(nn.exp(v_q - 1.0))
    if name == "reverse_kl":
        return -nn.mean(nn.exp(-v_p)) - nn.mean(v_q - 1.0)
    if name == "pearson":
        return nn.mean(v_p) - nn.mean(v_q * v_q * 0.25 + v_q)
    if name == "hellinger":
        return nn.mean(1.0 - nn.exp(-v_p)) - nn.mean(nn.exp(v_q) - 1.0)
    if name == "jensen_shannon":
        return _LOG2 - 0.5 * (nn.mean(softplus(-v_p)) + nn.mean(softplus(v_q)))
    return -nn.mean(softplus(-v_p)) - nn.mean(softplus(v_q))


def _first(sample: Sampler) -> int:
    return int(np.asarray(sample(np.random.default_rng(0), 1)).shape[1])


def estimate_divergence(
    sample_p: Sampler,
    sample_q: Sampler,
    name: str,
    steps: int = 500,
    batch: int = 256,
    hidden: int = 16,
    lr: float = 1e-2,
    eval_size: int = 8192,
    seed: int = DEFAULT_SEED,
) -> DivergenceEstimate:
    """Train ``V`` to maximize :func:`variational_bound`, then evaluate it on fresh samples.

    Parameters
    ----------
    sample_p, sample_q : callable
        ``sample(rng, n) -> (n, d)`` draws from ``P`` and ``Q``.
    name : str
        One of :data:`F_DIVERGENCES`.
    steps, batch : int
        Adam steps and samples per distribution per step.
    hidden : int
        Width of the two tanh hidden layers.
    lr : float
        Adam learning rate.
    eval_size : int
        Fresh samples per distribution for the final estimate.
    seed : int
        Seed for initialization and sampling.

    Returns
    -------
    DivergenceEstimate
        A lower bound on ``D_f(P || Q)`` up to sampling error.

    Examples
    --------
    >>> import numpy as np
    >>> same = lambda rng, n: rng.normal(size=(n, 1))
    >>> est = estimate_divergence(same, same, "pearson", steps=50)
    >>> bool(abs(est.estimate) < 0.05)
    True
    """
    _check(name)
    _validation.integer(steps, "steps", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    V = nn.MLP([_first(sample_p), hidden, hidden, 1], activation="tanh", rng=rng)
    opt = nn.Adam(V.parameters(), lr=lr)
    history = np.zeros(steps)
    for step in range(steps):
        xp = nn.Tensor(np.asarray(sample_p(rng, batch), dtype=float))
        xq = nn.Tensor(np.asarray(sample_q(rng, batch), dtype=float))
        bound = variational_bound(V(xp).reshape(-1), V(xq).reshape(-1), name)
        V.zero_grad()
        (-bound).backward()
        opt.step()
        history[step] = bound.item()
    eval_rng = np.random.default_rng(seed + 1)
    with nn.no_grad():
        xp = nn.Tensor(np.asarray(sample_p(eval_rng, eval_size), dtype=float))
        xq = nn.Tensor(np.asarray(sample_q(eval_rng, eval_size), dtype=float))
        estimate = variational_bound(V(xp).reshape(-1), V(xq).reshape(-1), name).item()
    return DivergenceEstimate(divergence=name, estimate=estimate, history=history)


def wasserstein_1d(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Exact ``W_1`` between two equal-size 1D samples: the mean gap of their order statistics.

    Parameters
    ----------
    a, b : array_like
        Samples of equal size; each is flattened.

    Returns
    -------
    float
        The distance, in the units of the samples.

    Raises
    ------
    ValueError
        The samples differ in size.

    Examples
    --------
    >>> wasserstein_1d([0.0, 1.0, 2.0], [3.0, 1.0, 2.0])
    1.0
    """
    a_arr = np.sort(np.asarray(a, dtype=float).reshape(-1))
    b_arr = np.sort(np.asarray(b, dtype=float).reshape(-1))
    if a_arr.shape != b_arr.shape:
        raise ValueError("samples must have equal sizes")
    return float(np.mean(np.abs(a_arr - b_arr)))


def parallel_lines(theta: npt.ArrayLike) -> ParallelLines:
    """Distances between ``(0, U[0, 1])`` and ``(theta, U[0, 1])`` (Arjovsky et al. 2017, Ex. 1).

    Parameters
    ----------
    theta : array_like
        Horizontal offsets of the second segment; flattened to ``(m,)``.

    Returns
    -------
    ParallelLines
        The Wasserstein, Jensen-Shannon, KL and total variation distances, each ``(m,)``. The
        Jensen-Shannon and KL values are in nats.

    Examples
    --------
    >>> r = parallel_lines([0.0, 0.3])
    >>> r.wasserstein.tolist(), r.jensen_shannon.round(4).tolist(), r.kl.tolist()
    ([0.0, 0.3], [0.0, 0.6931], [0.0, inf])
    """
    th = np.asarray(theta, dtype=float).reshape(-1)
    apart = th != 0
    return ParallelLines(
        theta=th,
        wasserstein=np.abs(th),
        jensen_shannon=np.where(apart, _LOG2, 0.0),
        kl=np.where(apart, np.inf, 0.0),
        total_variation=apart.astype(float),
    )


def estimate_wasserstein(
    sample_p: Sampler,
    sample_q: Sampler,
    steps: int = 500,
    constraint: str = "gradient_penalty",
    batch: int = 256,
    hidden: int = 16,
    lr: float = 5e-3,
    penalty: float = 10.0,
    clip: float = 0.05,
    eval_size: int = 8192,
    seed: int = DEFAULT_SEED,
) -> DivergenceEstimate:
    """Train a Lipschitz critic for ``W_1(P, Q) = sup_f E_P f - E_Q f``.

    Parameters
    ----------
    sample_p, sample_q : callable
        ``sample(rng, n) -> (n, d)`` draws.
    steps, batch : int
        Adam steps and samples per step.
    constraint : {"gradient_penalty", "weight_clip"}
        Gulrajani et al. (2017) with weight ``penalty``, or Arjovsky et al. (2017) with
        weights clipped to ``[-clip, clip]``.
    hidden : int
        Width of the critic's two leaky-ReLU layers. Narrow critics can get stuck at a
        negative slope: with a strong penalty, the slope has to pass through 0
        (penalty ``penalty``) to change sign.
    lr : float
        Adam learning rate (betas ``(0.5, 0.9)``).
    penalty, clip : float
        Strength of each constraint.
    eval_size : int
        Fresh samples for the final estimate.
    seed : int
        Seed for initialization and sampling.

    Returns
    -------
    DivergenceEstimate
        ``divergence`` is ``"wasserstein"``.

    Examples
    --------
    >>> import numpy as np
    >>> p = lambda rng, n: rng.normal(1.0, 1.0, (n, 1))
    >>> q = lambda rng, n: rng.normal(0.0, 1.0, (n, 1))
    >>> bool(abs(estimate_wasserstein(p, q, steps=150).estimate - 1.0) < 0.25)
    True
    """
    if constraint not in CONSTRAINTS:
        raise ValueError(f"constraint must be one of {CONSTRAINTS}")
    _validation.integer(steps, "steps", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    f = Critic([_first(sample_p), hidden, hidden, 1], rng=rng)
    opt = nn.Adam(f.parameters(), lr=lr, betas=(0.5, 0.9))
    history = np.zeros(steps)
    for step in range(steps):
        xp = np.asarray(sample_p(rng, batch), dtype=float)
        xq = np.asarray(sample_q(rng, batch), dtype=float)
        gap = nn.mean(f(nn.Tensor(xp))) - nn.mean(f(nn.Tensor(xq)))
        loss = -gap
        if constraint == "gradient_penalty":
            loss = loss + penalty * gradient_penalty(f, xp, xq, rng)
        f.zero_grad()
        loss.backward()
        opt.step()
        if constraint == "weight_clip":
            for p in f.parameters():
                np.clip(p.data, -clip, clip, out=p.data)
        history[step] = gap.item()
    eval_rng = np.random.default_rng(seed + 1)
    with nn.no_grad():
        tp = nn.Tensor(np.asarray(sample_p(eval_rng, eval_size), dtype=float))
        tq = nn.Tensor(np.asarray(sample_q(eval_rng, eval_size), dtype=float))
        estimate = (nn.mean(f(tp)) - nn.mean(f(tq))).item()
    return DivergenceEstimate(divergence="wasserstein", estimate=estimate, history=history)
