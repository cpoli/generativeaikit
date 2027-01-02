"""Mixtures of experts: Jacobs' gated local experts, noisy top-k and Switch routing."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.efficiency.core.base import RoutingStats

__all__ = ["MixtureOfExperts", "MoELayer", "importance_loss", "load_balancing_loss"]

Array = npt.NDArray[Any]


class MixtureOfExperts(nn.Module):
    """Linear experts and a softmax gate trained with the competitive mixture loss.

    ``E = -log sum_i g_i(x) exp(-||d - o_i(x)||^2 / 2)``: the gradient pulls each expert
    towards the target in proportion to its *posterior* responsibility, so experts
    compete for cases and specialize instead of cancelling each other's errors.

    Parameters
    ----------
    n_in, n_out : int
        Input and output sizes.
    n_experts : int
        Number of experts.
    rng : int or numpy.random.Generator
        Seed.

    References
    ----------
    Jacobs, Jordan, Nowlan and Hinton, *Adaptive Mixtures of Local Experts*, Neural
    Computation 3(1), 1991, equation 1.3.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> moe = ef.MixtureOfExperts(1, 1, n_experts=3, rng=0)
    >>> moe.gates(nn.Tensor(np.zeros((2, 1)))).data.sum(axis=1).tolist()
    [1.0, 1.0]
    """

    def __init__(self, n_in: int, n_out: int, n_experts: int, rng: Any = 0) -> None:
        super().__init__()
        _validation.integer(n_experts, "n_experts", minimum=1)
        g = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.experts = [
            nn.Linear(n_in, n_out, rng=g, init=nn.xavier_normal) for _ in range(n_experts)
        ]
        self.gate = nn.Linear(n_in, n_experts, rng=g, init=nn.xavier_normal)

    def gates(self, x: nn.Tensor) -> nn.Tensor:
        """The gate probabilities, the softmax of a linear map of ``x``.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(N, n_in)`` inputs.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(N, E)`` probabilities, each row summing to 1.
        """
        return nn.softmax(self.gate(x))

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """The blended prediction ``sum_i g_i(x) o_i(x)``.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(N, n_in)`` inputs.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(N, n_out)`` predictions.
        """
        out = nn.stack([e(x) for e in self.experts], axis=1)  # (N, E, out)
        return (out * self.gates(x).reshape((*x.shape[:-1], len(self.experts), 1))).sum(axis=1)

    def loss(self, x: nn.Tensor, d: Array) -> nn.Tensor:
        """The competitive loss ``-log sum_i g_i exp(-||d - o_i||^2 / 2)``, averaged over rows.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(N, n_in)`` inputs.
        d : numpy.ndarray
            ``(N, n_out)`` targets.

        Returns
        -------
        generativeaikit.neural.Tensor
            The scalar loss.
        """
        out = nn.stack([e(x) for e in self.experts], axis=1)
        sq = ((out - nn.Tensor(np.asarray(d)[:, None, :])) ** 2).sum(axis=-1)
        return -nn.logsumexp(nn.log_softmax(self.gate(x)) - sq * 0.5, axis=-1).mean()


def load_balancing_loss(probs: nn.Tensor, expert: Array, n_experts: int | None = None) -> nn.Tensor:
    """Switch's auxiliary loss ``E sum_i f_i P_i``.

    ``f_i`` is the fraction of token-expert assignments dispatched to expert ``i`` (a
    constant) and ``P_i`` the mean router probability of ``i`` (differentiable). It is 1
    for uniform probabilities and, when ``P = f``, equals ``E ||f||^2 >= 1`` with
    equality only for a perfectly balanced load.

    Parameters
    ----------
    probs : generativeaikit.neural.Tensor
        ``(N, E)`` router probabilities.
    expert : numpy.ndarray
        ``(N,)`` or ``(N, k)`` chosen experts.
    n_experts : int, optional
        ``E``; by default ``probs.shape[1]``.

    Returns
    -------
    generativeaikit.neural.Tensor
        The scalar loss, before any weighting.

    References
    ----------
    Fedus, Zoph and Shazeer, *Switch Transformers*, JMLR 23, 2022, equations 4-6.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> p = nn.Tensor(np.full((4, 2), 0.5))
    >>> ef.load_balancing_loss(p, np.array([0, 0, 0, 1])).item()
    1.0
    """
    E = probs.shape[1] if n_experts is None else n_experts
    f = np.bincount(np.asarray(expert).ravel(), minlength=E)[:E] / max(np.size(expert), 1)
    return (nn.Tensor(f) * probs.mean(axis=0)).sum() * float(E)


def importance_loss(gates: nn.Tensor) -> nn.Tensor:
    """Squared coefficient of variation of the per-expert importance ``sum_x g_i(x)``.

    Uses the population variance; zero exactly when every expert has equal importance.

    Parameters
    ----------
    gates : generativeaikit.neural.Tensor
        ``(N, E)`` gate values, such as ``gate_values`` of a :class:`MoELayer`.

    Returns
    -------
    generativeaikit.neural.Tensor
        The scalar loss, before any weighting.

    References
    ----------
    Shazeer, Mirhoseini, Maziarz, Davis, Le, Hinton and Dean, *Outrageously Large Neural
    Networks: The Sparsely-Gated Mixture-of-Experts Layer*, ICLR 2017, equations 6-7.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> ef.importance_loss(nn.Tensor(np.array([[1.0, 0.0], [0.0, 1.0]]))).item()
    0.0
    """
    imp = gates.sum(axis=0)
    m = imp.mean()
    return ((imp - m) ** 2).mean() / (m * m)


class MoELayer(nn.Module):
    """A sparsely gated feed-forward layer: top-k routing over MLP experts.

    Each token goes to the ``k`` experts with the largest router logits (plus, in
    training, Gaussian noise scaled by ``softplus(x W_noise)``). Gates are the router
    softmax restricted to the chosen experts: renormalized over them (Shazeer, the default
    for ``k > 1``) or left as the full-softmax probability (Switch, the default for
    ``k = 1``, which keeps a gradient to the router). With a ``capacity_factor`` each
    expert takes at most ``ceil(c N k / E)`` assignments, in token order; overflow is
    dropped (its gate is zero, so the token passes through the residual unchanged).

    After a call, ``aux_loss`` holds :func:`load_balancing_loss`, ``gate_values`` the
    ``(N, E)`` gates and ``stats`` a :class:`~generativeaikit.efficiency.RoutingStats`.

    Parameters
    ----------
    d_model : int
        Token size.
    n_experts : int
        Number of experts ``E``.
    k : int
        Experts per token.
    hidden : int, optional
        Expert hidden size; by default ``4 d_model``.
    capacity_factor : float, optional
        Capacity per expert relative to a perfectly balanced load; ``None`` is unlimited.
    noise : bool
        Add tunable router noise in training mode.
    normalize : bool, optional
        Renormalize gates over the chosen experts; by default ``k > 1``.
    rng : int or numpy.random.Generator
        Seed for the weights and the router noise.
    shared : int
        Further experts that see every token, outside the routing, as in DeepSeekMoE.

    References
    ----------
    Shazeer et al., ICLR 2017, Section 2.1; Fedus, Zoph and Shazeer, JMLR 2022, Section 2;
    Dai et al., ACL 2024 (shared experts).

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> moe = ef.MoELayer(4, n_experts=4, k=1, capacity_factor=1.0, rng=0)
    >>> y = moe(nn.Tensor(np.random.default_rng(0).normal(size=(8, 4))))
    >>> y.shape, int(moe.stats.load.sum() + moe.stats.dropped)
    ((8, 4), 8)
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int,
        k: int = 1,
        hidden: int | None = None,
        capacity_factor: float | None = None,
        noise: bool = False,
        normalize: bool | None = None,
        rng: Any = 0,
        shared: int = 0,
    ) -> None:
        super().__init__()
        _validation.integer(shared, "shared", minimum=0)
        _validation.integer(n_experts, "n_experts", minimum=1)
        _validation.integer(k, "k", minimum=1)
        if k > n_experts:
            raise ValueError(f"k = {k} exceeds n_experts = {n_experts}")
        if capacity_factor is not None:
            _validation.positive(capacity_factor, "capacity_factor")
        g = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        h = 4 * d_model if hidden is None else hidden
        self.experts = [nn.MLP([d_model, h, d_model], rng=g) for _ in range(n_experts)]
        self.router = nn.Linear(d_model, n_experts, bias=False, rng=g)
        self.noise_router = nn.Linear(d_model, n_experts, bias=False, rng=g) if noise else None
        self.shared = [nn.MLP([d_model, h, d_model], rng=g) for _ in range(shared)]
        self.k = k
        self.capacity_factor = capacity_factor
        self.normalize = k > 1 if normalize is None else normalize
        self._rng = g
        self.aux_loss: nn.Tensor | None = None
        self.gate_values: nn.Tensor | None = None
        self.stats: RoutingStats | None = None

    def _walk(self, prefix: str) -> Iterator[tuple[str, nn.Tensor]]:
        # The last batch's aux_loss and gate_values are tensors, but not parameters.
        outputs = {f"{prefix}aux_loss", f"{prefix}gate_values"}
        return (item for item in super()._walk(prefix) if item[0] not in outputs)

    def capacity(self, tokens: int) -> int | None:
        """The most assignments one expert accepts in a batch.

        Parameters
        ----------
        tokens : int
            Number of tokens ``N`` in the batch, over all sequences.

        Returns
        -------
        int or None
            ``ceil(c N k / E)``, or None when there is no ``capacity_factor``.
        """
        if self.capacity_factor is None:
            return None
        return math.ceil(self.capacity_factor * tokens * self.k / len(self.experts))

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Route each token to its experts and sum their gated outputs.

        Also sets ``aux_loss``, ``gate_values`` and ``stats`` for this batch.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(..., d_model)`` tokens; the leading axes are flattened for routing.

        Returns
        -------
        generativeaikit.neural.Tensor
            The shape of ``x``; for a token dropped by all of its experts, only the shared
            experts contribute (zero if there are none).
        """
        shape = x.shape
        E = len(self.experts)
        xf = x.reshape((-1, shape[-1]))
        N = xf.shape[0]
        logits = self.router(xf)
        if self.noise_router is not None and self.training:
            z = self.noise_router(xf)
            softplus = nn.softplus(z)
            logits = logits + nn.Tensor(self._rng.normal(size=(N, E))) * softplus
        probs = nn.softmax(logits)
        top = np.argsort(-logits.data, axis=1, kind="stable")[:, : self.k]
        rows = np.arange(N)[:, None]
        chosen = np.zeros((N, E), bool)
        chosen[rows, top] = True
        keep = chosen.copy()
        cap = self.capacity(N)
        dropped = 0
        if cap is not None:
            count = np.zeros(E, int)
            for j in range(self.k):
                for n in range(N):
                    e = top[n, j]
                    if count[e] < cap:
                        count[e] += 1
                    else:
                        keep[n, e] = False
                        dropped += 1
        gates = probs * nn.Tensor(keep.astype(float))
        if self.normalize:
            gates = gates / (probs * nn.Tensor(chosen.astype(float))).sum(axis=1, keepdims=True)
        out = nn.Tensor(np.zeros(xf.shape))
        for e, expert in enumerate(self.experts):
            idx = np.flatnonzero(keep[:, e])
            if idx.size == 0:
                continue
            y = expert(xf[idx]) * gates[idx, np.full(idx.size, e)].reshape((-1, 1))
            scatter = np.zeros((N, idx.size))
            scatter[idx, np.arange(idx.size)] = 1.0
            out = out + nn.Tensor(scatter) @ y
        for expert in self.shared:
            out = out + expert(xf)
        self.aux_loss = load_balancing_loss(probs, top, E)
        self.gate_values = gates
        self.stats = RoutingStats(
            expert=top, load=keep.sum(axis=0), importance=gates.data.sum(axis=0), dropped=dropped
        )
        return out.reshape(shape)
