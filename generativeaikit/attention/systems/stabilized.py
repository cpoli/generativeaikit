"""Attention with cleaner scores: normalized queries and keys, and a difference of softmaxes."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.attention.systems.self_attention import SelfAttention
from generativeaikit.attention.utils.heads import (
    Array,
    Rng,
    attend,
    merge_heads,
    probabilities,
    split_heads,
)
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["DifferentialAttention", "QKNormAttention"]


class QKNormAttention(SelfAttention):
    """Attention on unit queries and keys: the logits are ``g cos(q, k)``, never beyond ``g``.

    Parameters
    ----------
    d_model : int
        The model width; must be divisible by ``n_heads``.
    n_heads : int
        The number of heads.
    rng : numpy.random.Generator or int
        The generator, or the seed, of the initial weights.
    bias : bool
        Give the projections bias terms (default ``True``).
    causal : bool
        Hide later keys from each query (default ``True``).
    gain : float
        The initial value of the learned scale ``g``, one per layer (default 10). Henry et al.
        suggest ``log2(L^2 - L)`` for sequences of length ``L``.

    References
    ----------
    A. Henry et al., "Query-key normalization for transformers", *Findings of EMNLP*, 2020.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> x = nn.Tensor(np.random.default_rng(0).normal(size=(1, 5, 8)))
    >>> attn = QKNormAttention(8, 2, rng=0, bias=False)
    >>> before = attn.probs(x)
    >>> attn.qkv.weight.data *= 100.0
    >>> bool(np.allclose(before, attn.probs(x), rtol=1e-4))
    True
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: Rng = DEFAULT_SEED,
        bias: bool = True,
        causal: bool = True,
        *,
        gain: float = 10.0,
    ) -> None:
        super().__init__(d_model, n_heads, rng, bias, causal)
        _validation.positive(gain, "gain")
        self.gain = nn.Tensor(np.array([gain]), requires_grad=True)

    def project(
        self, x: nn.Tensor, kv_cache: nn.KVCache | None
    ) -> tuple[nn.Tensor, nn.Tensor, nn.Tensor]:
        """Unit queries times ``g sqrt(d)`` and unit keys, so the usual scaling leaves ``g cos``.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(B, T, d_model)`` input.
        kv_cache : generativeaikit.neural.KVCache, optional
            The cache of earlier keys and values, updated in place.

        Returns
        -------
        tuple of generativeaikit.neural.Tensor
            ``q`` ``(B, H, T, d)``, ``k`` and ``v`` ``(B, H, S, d)``.
        """
        q, k, v = (split_heads(t, self.n_heads) for t in self._split_qkv(x))
        # rms_norm gives vectors of length sqrt(d)
        q = nn.rms_norm(q, eps=1e-12) * self.gain
        k = nn.rms_norm(k, eps=1e-12) * (1.0 / np.sqrt(self.head_dim))
        if kv_cache is not None:
            k, v = kv_cache.update(k, v)
        return q, k, v


class DifferentialAttention(SelfAttention):
    """The difference of two attention maps: ``(softmax(A1) - lambda softmax(A2)) V``.

    Each head has two sets of queries and keys. What both maps attend to, such as a
    background spread over irrelevant tokens, cancels. The scalar ``lambda`` is learned
    from ``lambda_init`` through four vectors per layer, and each head's output is RMS-normalized
    and scaled by ``1 - lambda_init``.

    Parameters
    ----------
    d_model : int
        The model width; must be divisible by ``n_heads``.
    n_heads : int
        The number of heads.
    rng : numpy.random.Generator or int
        The generator, or the seed, of the initial weights.
    bias : bool
        Give the projections bias terms (default ``True``).
    causal : bool
        Hide later keys from each query (default ``True``).
    lambda_init : float
        The starting value of ``lambda``, in ``(0, 1)`` (default 0.8).

    Raises
    ------
    ValueError
        ``lambda_init`` is outside ``(0, 1)``.

    References
    ----------
    T. Ye et al., "Differential transformer", *ICLR*, 2025.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> x = nn.Tensor(np.random.default_rng(0).normal(size=(1, 5, 8)))
    >>> attn = DifferentialAttention(8, 2, rng=0)
    >>> bool(np.allclose(attn.probs(x).sum(-1), 1 - attn.mix().data, rtol=1e-5))
    True
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: Rng = DEFAULT_SEED,
        bias: bool = True,
        causal: bool = True,
        *,
        lambda_init: float = 0.8,
    ) -> None:
        if not 0 < lambda_init < 1:
            raise ValueError(f"lambda_init must be in (0, 1), not {lambda_init}")
        super().__init__(d_model, n_heads, rng, bias, causal)
        self.lambda_init = lambda_init
        draw = self.gen.normal(0.0, 0.1, (4, self.head_dim))
        self.lam = nn.Tensor(draw, requires_grad=True)

    def _init_projections(self, bias: bool) -> None:
        self.qkv = nn.Linear(self.d_model, 5 * self.d_model, bias=bias, rng=self.gen)

    def mix(self) -> nn.Tensor:
        """The current weight of the second map.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``lambda = exp(l1 . l2) - exp(l3 . l4) + lambda_init``, a scalar.
        """
        one = nn.exp((self.lam[0] * self.lam[1]).sum())
        two = nn.exp((self.lam[2] * self.lam[3]).sum())
        return one - two + self.lambda_init

    def _maps(self, x: nn.Tensor) -> tuple[nn.Tensor, ...]:
        D, out = self.d_model, self.qkv(x)
        return tuple(split_heads(out[..., i * D : (i + 1) * D], self.n_heads) for i in range(5))

    def forward(
        self,
        x: nn.Tensor,
        mask: npt.ArrayLike | None = None,
        kv_cache: nn.KVCache | None = None,
    ) -> nn.Tensor:
        """Attend with both maps and subtract.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(B, T, d_model)`` input.
        mask : array_like, optional
            Broadcastable to ``(B, H, T, S)``, ``True`` where attention is blocked.
        kv_cache : generativeaikit.neural.KVCache, optional
            The cache of earlier keys and values, updated in place.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, d_model)`` output.
        """
        self._check(x)
        offset = 0 if kv_cache is None else kv_cache.length
        q1, q2, k1, k2, v = self._maps(x)
        if kv_cache is not None:
            k, v = kv_cache.update(nn.concat([k1, k2], axis=-1), v)
            k1, k2 = k[..., : self.head_dim], k[..., self.head_dim :]
        full = self._mask(x.shape[1], offset, mask)
        y = attend(q1, k1, v, full) - attend(q2, k2, v, full) * self.mix()
        y = nn.rms_norm(y) * (1.0 - self.lambda_init)
        out: nn.Tensor = self.proj(merge_heads(y))
        return out

    def probs(self, x: nn.Tensor, mask: npt.ArrayLike | None = None) -> Array:
        """The differential weights, which may be negative.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(B, T, d_model)`` input.
        mask : array_like, optional
            Broadcastable to ``(B, H, T, T)``, ``True`` where attention is blocked.

        Returns
        -------
        numpy.ndarray
            ``(B, H, T, T)`` weights; each row sums to ``1 - lambda``.
        """
        self._check(x)
        full = self._mask(x.shape[1], 0, mask)
        with nn.no_grad():
            q1, q2, k1, k2, _ = self._maps(x)
            lam = float(self.mix().data)
        first = probabilities(q1.data, k1.data, full)
        return np.asarray(first - lam * probabilities(q2.data, k2.data, full), dtype=np.float64)
