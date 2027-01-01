"""YaRN: extend a rotary model's context one frequency band at a time."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.attention.systems.positions import RotaryAttention
from generativeaikit.attention.utils.heads import Array, Rng, split_heads
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["YaRNAttention", "yarn_frequencies", "yarn_temperature"]


def yarn_frequencies(
    dim: int,
    scale: float,
    context: int,
    base: float = 10000.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> Array:
    """Rotary frequencies interpolated only where a pair turns too slowly to repeat.

    A pair that makes more than ``beta_fast`` turns over the trained ``context`` keeps its
    frequency, one that makes fewer than ``beta_slow`` is divided by ``scale`` as in
    position interpolation, and a linear ramp in the pair index joins the two.

    Parameters
    ----------
    dim : int
        The size of a head, even.
    scale : float
        The context extension ``s``, at least 1.
    context : int
        The number of positions the model was trained on.
    base : float
        The base of the rotary frequencies (default 10000).
    beta_fast, beta_slow : float
        The turns over ``context`` at the two ends of the ramp (defaults 32 and 1).

    Returns
    -------
    numpy.ndarray
        ``(dim / 2,)`` angles per position, fastest first.

    Raises
    ------
    ValueError
        ``dim`` is odd, ``scale`` is below 1, or ``beta_fast`` is not above ``beta_slow``.

    References
    ----------
    B. Peng et al., "YaRN: efficient context window extension of large language models",
    *ICLR*, 2024, eq. 13.

    Examples
    --------
    >>> import numpy as np
    >>> ratio = yarn_frequencies(64, 4.0, 2048) / yarn_frequencies(64, 1.0, 2048)
    >>> bool(np.isclose(ratio[0], 1.0)), bool(np.isclose(ratio[-1], 0.25))
    (True, True)
    """
    _validation.integer(dim, "dim", minimum=2)
    _validation.integer(context, "context", minimum=1)
    _validation.positive(base, "base")
    _validation.positive(beta_slow, "beta_slow")
    if dim % 2:
        raise ValueError(f"rotary embeddings need an even head dimension, not {dim}")
    if scale < 1:
        raise ValueError(f"scale must be at least 1, not {scale}")
    if beta_fast <= beta_slow:
        raise ValueError("beta_fast must be larger than beta_slow")
    pair = np.arange(0, dim, 2)
    theta = base ** (-pair / dim)

    def index(turns: float) -> float:
        return float(dim * np.log(context / (2 * np.pi * turns)) / (2 * np.log(base)))

    low, high = index(beta_fast), index(beta_slow)
    keep = 1.0 - np.clip((pair / 2 - low) / (high - low), 0.0, 1.0)
    return np.asarray(theta * (keep + (1.0 - keep) / scale))


def yarn_temperature(scale: float) -> float:
    """The factor ``0.1 ln(s) + 1`` by which YaRN multiplies queries and keys.

    Parameters
    ----------
    scale : float
        The context extension ``s``, at least 1.

    Returns
    -------
    float
        The factor; the logits grow by its square, which sharpens the softmax to make up
        for the extra keys.

    References
    ----------
    B. Peng et al., "YaRN: efficient context window extension of large language models",
    *ICLR*, 2024, eq. 15.

    Examples
    --------
    >>> yarn_temperature(1.0), round(yarn_temperature(16.0), 3)
    (1.0, 1.277)
    """
    if scale < 1:
        raise ValueError(f"scale must be at least 1, not {scale}")
    return float(0.1 * np.log(scale) + 1.0)


class YaRNAttention(RotaryAttention):
    """Rotary attention with :func:`yarn_frequencies` and :func:`yarn_temperature`.

    It has the same weights as :class:`~generativeaikit.attention.RotaryAttention`, so a
    trained model's state loads unchanged; with ``scale = 1`` the two are equal.

    Parameters
    ----------
    d_model : int
        The model width.
    n_heads : int
        The number of heads; the head size must be even.
    rng : numpy.random.Generator or int
        The generator, or the seed, of the initial weights.
    bias : bool
        Give the projections bias terms (default ``True``).
    causal : bool
        Hide later keys from each query (default ``True``).
    base : float
        The base of the rotary frequencies (default 10000).
    scale : float
        The context extension (default 1).
    context : int
        The number of positions the model was trained on (default 2048).
    beta_fast, beta_slow : float
        The ends of the ramp, in turns over ``context`` (defaults 32 and 1).

    References
    ----------
    B. Peng et al., "YaRN: efficient context window extension of large language models",
    *ICLR*, 2024.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit.attention import RotaryAttention
    >>> x = nn.Tensor(np.random.default_rng(0).normal(size=(1, 5, 8)))
    >>> rope, yarn = RotaryAttention(8, 2, rng=0), YaRNAttention(8, 2, rng=0, scale=1.0)
    >>> bool(np.allclose(rope(x).data, yarn(x).data, rtol=1e-5))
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
        base: float = 10000.0,
        scale: float = 1.0,
        context: int = 2048,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
    ) -> None:
        super().__init__(d_model, n_heads, rng, bias, causal, base=base)
        self.scale = scale
        self.frequencies = yarn_frequencies(
            self.head_dim, scale, context, base, beta_fast, beta_slow
        )
        self.temperature = yarn_temperature(scale)

    def project(
        self, x: nn.Tensor, kv_cache: nn.KVCache | None
    ) -> tuple[nn.Tensor, nn.Tensor, nn.Tensor]:
        """Queries and keys rotated by the YaRN frequencies and scaled by the temperature.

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
        offset = 0 if kv_cache is None else kv_cache.length
        q, k, v = (split_heads(t, self.n_heads) for t in self._split_qkv(x))
        theta = (offset + np.arange(x.shape[1]))[:, None] * self.frequencies
        cos, sin = np.cos(theta) * self.temperature, np.sin(theta) * self.temperature
        h = self.head_dim // 2

        def rotate(t: nn.Tensor) -> nn.Tensor:
            a, b = t[..., :h], t[..., h:]
            return nn.concat([a * cos - b * sin, a * sin + b * cos], axis=-1)

        q, k = rotate(q), rotate(k)
        if kv_cache is not None:
            k, v = kv_cache.update(k, v)
        return q, k, v
