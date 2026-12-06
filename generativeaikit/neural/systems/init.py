"""Weight initializers: plain arrays drawn from a seeded generator.

A 2-D shape is ``(fan_in, fan_out)``, matching ``x @ W`` in :class:`~generativeaikit.neural.Linear`.
A shape with more axes is a convolution kernel ``(out_channels, in_channels, *kernel)``,
whose fans are multiplied by the kernel size.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit.neural.core.tensor import Array

__all__ = ["fans", "he_normal", "he_uniform", "init_normal", "xavier_normal", "xavier_uniform"]


def _check(shape: Sequence[int], rng: np.random.Generator) -> tuple[int, ...]:
    shape = tuple(shape)
    if not shape:
        raise ValueError("an initializer needs at least one axis")
    for n in shape:
        _validation.integer(n, "shape entry", minimum=1)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    return shape


def fans(shape: Sequence[int]) -> tuple[int, int]:
    """``(fan_in, fan_out)`` of a weight shape (see the module docstring).

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> nn.fans((3, 4)), nn.fans((8, 3, 5, 5)), nn.fans((7,))
    ((3, 4), (75, 200), (7, 7))
    """
    shape = tuple(shape)
    if len(shape) == 1:
        return shape[0], shape[0]
    if len(shape) == 2:
        return shape[0], shape[1]
    receptive = int(np.prod(shape[2:]))
    return shape[1] * receptive, shape[0] * receptive


def init_normal(shape: Sequence[int], rng: np.random.Generator, std: float = 0.02) -> Array:
    """``N(0, std^2)`` entries; ``std = 0.02`` is the GPT-2 choice (Radford et al. 2019).

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.init_normal((2, 3), np.random.default_rng(0)).shape
    (2, 3)
    """
    shape = _check(shape, rng)
    _validation.positive(std, "std")
    return rng.normal(0.0, std, shape)


def xavier_uniform(shape: Sequence[int], rng: np.random.Generator, gain: float = 1.0) -> Array:
    """``U(-a, a)`` with ``a = gain * sqrt(6 / (fan_in + fan_out))``.

    Keeps the activation and gradient variances equal across a linear-tanh stack.

    References
    ----------
    X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward
    neural networks", *AISTATS*, 2010, eq. 16.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> bool(np.abs(nn.xavier_uniform((3, 3), np.random.default_rng(0))).max() <= 1.0)
    True
    """
    shape = _check(shape, rng)
    _validation.positive(gain, "gain")
    fan_in, fan_out = fans(shape)
    a = gain * np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-a, a, shape)


def xavier_normal(shape: Sequence[int], rng: np.random.Generator, gain: float = 1.0) -> Array:
    """``N(0, s^2)`` with ``s = gain * sqrt(2 / (fan_in + fan_out))`` (Glorot & Bengio 2010).

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.xavier_normal((4, 4), np.random.default_rng(0)).shape
    (4, 4)
    """
    shape = _check(shape, rng)
    _validation.positive(gain, "gain")
    fan_in, fan_out = fans(shape)
    return rng.normal(0.0, gain * np.sqrt(2.0 / (fan_in + fan_out)), shape)


def he_normal(shape: Sequence[int], rng: np.random.Generator) -> Array:
    """``N(0, 2 / fan_in)``: keeps the variance constant through ReLU layers.

    References
    ----------
    K. He, X. Zhang, S. Ren and J. Sun, "Delving deep into rectifiers", *ICCV*, 2015,
    eq. 10.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.he_normal((4, 4), np.random.default_rng(0)).shape
    (4, 4)
    """
    shape = _check(shape, rng)
    return rng.normal(0.0, np.sqrt(2.0 / fans(shape)[0]), shape)


def he_uniform(shape: Sequence[int], rng: np.random.Generator) -> Array:
    """``U(-a, a)`` with ``a = sqrt(6 / fan_in)``, the same variance as :func:`he_normal`.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> bool(np.abs(nn.he_uniform((6, 2), np.random.default_rng(0))).max() <= 1.0)
    True
    """
    shape = _check(shape, rng)
    a = np.sqrt(6.0 / fans(shape)[0])
    return rng.uniform(-a, a, shape)
