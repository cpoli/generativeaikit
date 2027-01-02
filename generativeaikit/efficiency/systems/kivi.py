"""Quantizing the key-value cache to a few bits."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn

__all__ = ["QuantizedKVCache", "minmax_quantize"]

Array = npt.NDArray[Any]


def minmax_quantize(
    x: npt.ArrayLike, bits: int, axis: int | tuple[int, ...] | None = None
) -> Array:
    """Round to ``2**bits`` even levels between the minimum and the maximum of each group.

    Unlike :func:`zeropoint_quantize`, the range is not stretched to contain zero, which
    matters when four levels have to cover values that all sit far from it.

    Parameters
    ----------
    x : array_like
        Values to quantize.
    bits : int
        Bits per value, at least 1.
    axis : int or tuple of int, optional
        Axes that share one grid; by default the whole array does.

    Returns
    -------
    numpy.ndarray
        The rounded values, of the shape of ``x``.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> ef.minmax_quantize([10.0, 10.9, 12.2, 13.0], bits=2).tolist()
    [10.0, 11.0, 12.0, 13.0]
    """
    _validation.integer(bits, "bits", minimum=1)
    a = np.asarray(x, dtype=float)
    low = a.min(axis=axis, keepdims=True)
    scale = (a.max(axis=axis, keepdims=True) - low) / (2**bits - 1)
    safe = np.where(scale > 0, scale, 1.0)
    out: Array = low + scale * np.rint((a - low) / safe)
    return out


class QuantizedKVCache(nn.KVCache):
    """A key-value cache that keeps old tokens in a few bits, as KIVI does.

    A few *channels* (coordinates) of the keys are large for every token, so keys get one
    grid per channel, over ``group`` consecutive tokens; values have no such pattern and get
    one grid per token. The most recent tokens stay in full precision until ``group`` of them
    are older than the last ``residual``. Each sequence of the batch has its own grids. The
    rounded numbers are kept as floats, so the cache shows the error of ``bits`` bits, not
    the memory saved.

    Parameters
    ----------
    bits : int
        Bits per stored number.
    group : int
        Tokens quantized together.
    residual : int
        Most recent tokens always kept in full precision.
    key_grid, value_grid : {"channel", "token"}
        What shares one grid: a channel over the group's tokens, or a token over all its
        heads and channels. The defaults are KIVI's.

    References
    ----------
    Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, ICML 2024.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> model = ef.load_gpt()
    >>> cache = [ef.QuantizedKVCache(bits=2, group=4, residual=4) for _ in model.blocks]
    >>> model(ef.corpus("val")[None, :20], cache).shape
    (1, 20, 84)
    >>> cache[0].length, cache[0].quantized
    (20, 16)
    """

    def __init__(
        self,
        bits: int = 2,
        group: int = 8,
        residual: int = 8,
        key_grid: str = "channel",
        value_grid: str = "token",
    ) -> None:
        super().__init__()
        _validation.integer(bits, "bits", minimum=1)
        _validation.integer(group, "group", minimum=1)
        _validation.integer(residual, "residual", minimum=0)
        if not {key_grid, value_grid} <= {"channel", "token"}:
            raise ValueError('key_grid and value_grid must be "channel" or "token"')
        self.bits, self.group, self.residual = bits, group, residual
        self.key_grid, self.value_grid = key_grid, value_grid
        self.quantized = 0

    def update(self, k: nn.Tensor, v: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Append the new positions, quantize those that are old enough, and return all.

        Parameters
        ----------
        k, v : generativeaikit.neural.Tensor
            Keys and values of the new tokens, of shape ``(batch, heads, new, head_dim)``.

        Returns
        -------
        k, v : generativeaikit.neural.Tensor
            All keys and values so far, of shape ``(batch, heads, length, head_dim)``.
        """
        keys, values = (t.data.copy() for t in super().update(k, v))
        while keys.shape[-2] - self.quantized >= self.group + self.residual:
            old = slice(self.quantized, self.quantized + self.group)
            for x, grid in ((keys, self.key_grid), (values, self.value_grid)):
                axis = -2 if grid == "channel" else (1, 3)
                x[:, :, old] = minmax_quantize(x[:, :, old], self.bits, axis)
            self.quantized += self.group
        self.k, self.v = nn.Tensor(keys), nn.Tensor(values)
        return self.k, self.v
