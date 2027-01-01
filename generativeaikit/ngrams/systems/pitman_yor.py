r"""The hierarchical Pitman-Yor language model (Teh, 2006).

Every context :math:`u` has a Pitman-Yor distribution :math:`G_u \sim
\mathrm{PY}(d_{|u|}, \theta_{|u|}, G_{\pi(u)})` whose base is the
distribution of the context :math:`\pi(u)` one token shorter, down to the
uniform distribution. In the Chinese-restaurant picture, each context is a
restaurant whose customers are word tokens sitting at tables; a new table
sends one customer to the parent restaurant. With :math:`c_{uw}` customers
and :math:`t_{uw}` tables for word :math:`w`,

.. math::

   P(w \mid u) = \frac{c_{uw} - d\,t_{uw}}{\theta + c_{u\cdot}}
   + \frac{\theta + d\,t_{u\cdot}}{\theta + c_{u\cdot}}\,P(w \mid \pi(u)),

which is interpolated Kneser-Ney when every :math:`t_{uw} = 1` and
:math:`\theta = 0`. The seating and the hyperparameters are sampled by
Gibbs sampling, with Teh's auxiliary variables for :math:`d` and :math:`\theta`.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.ngrams.core.base import (
    FloatArray,
    IntArray,
    ModelLevel,
    NGramModel,
    PitmanYorResult,
    _codes,
)

__all__ = ["hpylm"]


Context = tuple[int, ...]


class _Restaurant:
    __slots__ = ("customers", "n_tables", "tables")

    def __init__(self) -> None:
        self.tables: dict[int, list[int]] = {}
        self.customers = 0
        self.n_tables = 0


class _Hierarchy:
    """Restaurants keyed by context tuples; ``d[m]`` and ``theta[m]`` per context length."""

    def __init__(
        self,
        vocab_size: int,
        order: int,
        d: FloatArray,
        theta: FloatArray,
        rng: np.random.Generator,
    ) -> None:
        self.V = vocab_size
        self.order = order
        self.d = d
        self.theta = theta
        self.rng = rng
        self.restaurants: dict[Context, _Restaurant] = {}

    def _probs(self, u: Context, w: int) -> list[float]:
        """``P(w | u[m:])`` for every suffix, shortest context last; the base is ``1/V``."""
        p = 1.0 / self.V
        out = [p]
        for m in range(len(u) + 1):
            r = self.restaurants.get(u[len(u) - m :])
            if r is not None and r.customers:
                d, th = self.d[m], self.theta[m]
                sizes = r.tables.get(w, [])
                p = (sum(sizes) - d * len(sizes) + (th + d * r.n_tables) * p) / (th + r.customers)
            out.append(p)
        return out[::-1]  # out[i] is the context u[i:], out[-1] the base

    def add(self, u: Context, w: int) -> None:
        probs = self._probs(u, w)
        for i in range(len(u) + 1):
            m = len(u) - i
            r = self.restaurants.setdefault(u[i:], _Restaurant())
            sizes = r.tables.setdefault(w, [])
            d, th = self.d[m], self.theta[m]
            weights = np.array(
                [max(s - d, 0.0) for s in sizes] + [(th + d * r.n_tables) * probs[i + 1]]
            )
            k = int(np.searchsorted(np.cumsum(weights), self.rng.random() * weights.sum(), "right"))
            r.customers += 1
            if k < len(sizes):
                sizes[k] += 1
                return
            sizes.append(1)
            r.n_tables += 1

    def remove(self, u: Context, w: int) -> None:
        for i in range(len(u) + 1):
            r = self.restaurants[u[i:]]
            sizes = r.tables[w]
            cum = np.cumsum(sizes)
            k = int(np.searchsorted(cum, self.rng.random() * cum[-1], "right"))
            sizes[k] -= 1
            r.customers -= 1
            if sizes[k]:
                return
            sizes.pop(k)
            r.n_tables -= 1
            if not sizes:
                del r.tables[w]

    def resample(self) -> None:
        """Teh's auxiliary-variable updates, with Beta(1, 1) and Gamma(1, 1) priors."""
        rng = self.rng
        for m in range(self.order):
            d, th = self.d[m], self.theta[m]
            sum_y = sum_1my = sum_1mz = sum_logx = 0.0
            for u, r in self.restaurants.items():
                if len(u) != m or r.n_tables < 2:
                    continue
                sum_logx += np.log(rng.beta(th + 1, r.customers - 1))
                i = np.arange(1, r.n_tables)
                y = rng.random(i.size) < th / (th + d * i)
                sum_y += y.sum()
                sum_1my += (~y).sum()
                for sizes in r.tables.values():
                    for s in sizes:
                        j = np.arange(1, s)
                        sum_1mz += (rng.random(j.size) >= (j - 1) / (j - d)).sum()
            self.d[m] = rng.beta(1 + sum_1my, 1 + sum_1mz)
            self.theta[m] = rng.gamma(1 + sum_y, 1 / (1 - sum_logx))

    def total_tables(self) -> int:
        return sum(r.n_tables for r in self.restaurants.values())

    def export(self) -> NGramModel:
        levels = []
        for m in range(self.order):
            ctx, ngrams, values, weights = [], [], [], []
            d, th = self.d[m], self.theta[m]
            for u, r in sorted(self.restaurants.items()):
                if len(u) != m or not r.customers:
                    continue
                ctx.append(u)
                weights.append((th + d * r.n_tables) / (th + r.customers))
                for w, sizes in r.tables.items():
                    ngrams.append((*u, w))
                    values.append((sum(sizes) - d * len(sizes)) / (th + r.customers))
            ctx_codes = _codes(np.array(ctx, dtype=np.int64).reshape(len(ctx), m), self.V)
            gram_codes = _codes(np.array(ngrams, dtype=np.int64).reshape(-1, m + 1), self.V)
            order = np.argsort(gram_codes)
            levels.append(
                ModelLevel(
                    m + 1,
                    gram_codes[order],
                    np.array(values)[order],
                    ctx_codes,
                    np.array(weights),
                )
            )
        return NGramModel("hierarchical Pitman-Yor", self.V, tuple(levels))


def hpylm(
    ids: IntArray,
    vocab_size: int,
    order: int,
    sweeps: int = 3,
    seed: int = DEFAULT_SEED,
    discount: float = 0.5,
    strength: float = 1.0,
    resample: bool = True,
) -> PitmanYorResult:
    r"""Fit a hierarchical Pitman-Yor n-gram model by Gibbs sampling.

    Seats every token with a full history in turn, then runs ``sweeps``
    Gibbs sweeps, each removing and re-seating every token and (with
    ``resample``) drawing new :math:`d_m, \theta_m` per context length.

    Parameters
    ----------
    ids
        Training token ids in ``[0, vocab_size)``.
    vocab_size
        The vocabulary size.
    order
        The n of the model.
    sweeps
        Gibbs sweeps after the initial seating.
    seed
        Seeds the sampler.
    discount
        Initial :math:`d \in [0, 1)` for every level.
    strength
        Initial :math:`\theta > 0` for every level.
    resample
        Whether to sample the hyperparameters, including after the seating.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.PitmanYorResult
        The predictive model of the final seating and the sampled trajectory.

    References
    ----------
    Y. W. Teh, "A hierarchical Bayesian language model based on Pitman-Yor
    processes", *Proc. COLING/ACL*, 985-992 (2006).

    Examples
    --------
    >>> fit = hpylm(np.array([0, 1, 0, 1, 0, 2]), 3, 2, sweeps=1)
    >>> round(float(fit.model.prob(np.zeros((3, 1)), np.arange(3)).sum()), 10)
    1.0
    """
    _validation.array(ids, "ids", ndim=1, kind="iu")
    _validation.integer(vocab_size, "vocab_size", 1)
    _validation.integer(order, "order", 1)
    _validation.integer(sweeps, "sweeps", 0)
    _validation.seed(seed)
    _validation.positive(strength, "strength")
    if not 0 <= discount < 1:
        raise ValueError("discount must lie in [0, 1)")
    if len(ids) < order:
        raise ValueError("ids must hold at least `order` tokens")
    if np.min(ids) < 0 or np.max(ids) >= vocab_size:
        raise ValueError("ids must lie in [0, vocab_size)")
    rng = np.random.default_rng(seed)
    h = _Hierarchy(
        vocab_size, order, np.full(order, float(discount)), np.full(order, float(strength)), rng
    )
    data = [
        (tuple(int(x) for x in ids[t - order + 1 : t]), int(ids[t]))
        for t in range(order - 1, len(ids))
    ]
    discounts, strengths, tables = [], [], []

    def record() -> None:
        if resample:
            h.resample()
        discounts.append(h.d.copy())
        strengths.append(h.theta.copy())
        tables.append(h.total_tables())

    for u, w in data:
        h.add(u, w)
    record()
    for _ in range(sweeps):
        for u, w in data:
            h.remove(u, w)
            h.add(u, w)
        record()
    return PitmanYorResult(h.export(), np.array(discounts), np.array(strengths), np.array(tables))
