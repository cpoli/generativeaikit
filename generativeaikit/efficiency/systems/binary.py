"""Binarized networks: weights and activations of one bit, trained straight through."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.efficiency.systems.bitnet import straight_through

__all__ = ["BinaryLinear", "BinaryMLP", "binarize", "xnor_matmul"]

Array = npt.NDArray[Any]

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)


def _sign(x: Array) -> Array:
    return np.where(x >= 0, 1.0, -1.0)


def binarize(x: nn.Tensor) -> nn.Tensor:
    """``sign(x)`` forward (with ``sign(0) = 1``), the gradient of ``clip(x, -1, 1)`` backward.

    The gradient passes straight through where ``|x| <= 1`` and is cancelled elsewhere.

    Parameters
    ----------
    x : generativeaikit.neural.Tensor
        Real values of any shape.

    Returns
    -------
    generativeaikit.neural.Tensor
        Values in ``{-1, 1}``, of the shape of ``x``.

    References
    ----------
    Hubara, Courbariaux, Soudry, El-Yaniv and Bengio, *Binarized Neural Networks*, NeurIPS
    2016.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> x = nn.Tensor(np.array([-3.0, -0.2, 0.7]), requires_grad=True)
    >>> y = ef.binarize(x)
    >>> y.sum().backward()
    >>> y.data.tolist(), x.grad.tolist()
    ([-1.0, -1.0, 1.0], [0.0, 1.0, 1.0])
    """
    inside = (np.abs(x.data) <= 1.0).astype(np.float64)
    return straight_through(x * nn.Tensor(inside), _sign(x.data))


class BinaryLinear(nn.Module):
    """``y = binarize(x) binarize(W) / sqrt(n_in)``, with a real latent ``W`` in ``[-1, 1]``.

    The optimizer updates ``W``. Before each use it is clipped back to ``[-1, 1]``, since a
    larger weight has the same sign and no gradient. The ``1 / sqrt(n_in)`` keeps the output
    of unit size and is absorbed by the normalization that follows.

    Parameters
    ----------
    n_in, n_out : int
        Input and output sizes.
    binary_input : bool
        Binarize the input too. Turn it off for the first layer, which reads real data.
    rng : int or numpy.random.Generator
        Seed of the latent weights, uniform in ``[-1, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> y = ef.BinaryLinear(4, 2, rng=0)(nn.Tensor(np.ones((1, 4))))
    >>> (2 * y.data).tolist()  # sums of four signs
    [[2.0, 0.0]]
    """

    def __init__(self, n_in: int, n_out: int, binary_input: bool = True, rng: Any = 0) -> None:
        super().__init__()
        _validation.integer(n_in, "n_in", minimum=1)
        _validation.integer(n_out, "n_out", minimum=1)
        g = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.weight = nn.Tensor(g.uniform(-1.0, 1.0, (n_in, n_out)), requires_grad=True)
        self.binary_input = binary_input

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Multiply the input by the weight signs.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(..., n_in)`` inputs.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(..., n_out)`` outputs.
        """
        np.clip(self.weight.data, -1.0, 1.0, out=self.weight.data)
        a = binarize(x) if self.binary_input else x
        out: nn.Tensor = a @ binarize(self.weight) * (1.0 / np.sqrt(self.weight.shape[0]))
        return out


class BinaryMLP(nn.Module):
    """A binarized multilayer perceptron, each binary layer followed by a LayerNorm.

    The first layer reads real inputs; every later one sees only signs. The paper uses batch
    normalization, replaced here by :class:`~generativeaikit.neural.LayerNorm`.

    Parameters
    ----------
    sizes : sequence of int
        Layer widths, from input to output.
    rng : int or numpy.random.Generator
        Seed of the latent weights.

    References
    ----------
    Hubara, Courbariaux, Soudry, El-Yaniv and Bengio, *Binarized Neural Networks*, NeurIPS
    2016.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> ef.BinaryMLP([3, 8, 2], rng=0)(nn.Tensor(np.zeros((5, 3)))).shape
    (5, 2)
    """

    def __init__(self, sizes: Sequence[int], rng: Any = 0) -> None:
        super().__init__()
        if len(sizes) < 2:
            raise ValueError("sizes needs an input and an output width")
        g = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        pairs = list(zip(sizes[:-1], sizes[1:], strict=True))
        self.layers = [BinaryLinear(a, b, i > 0, g) for i, (a, b) in enumerate(pairs)]
        self.norms = [nn.LayerNorm(b) for _, b in pairs]

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Apply the network.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(..., sizes[0])`` real inputs.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(..., sizes[-1])`` normalized outputs, used as logits.
        """
        for layer, norm in zip(self.layers, self.norms, strict=True):
            x = norm(layer(x))
        return x


def xnor_matmul(A: Array, B: Array) -> Array:
    """``A @ B`` for matrices of signs, by XOR and bit counting on packed bits.

    Two vectors of ``n`` signs that differ in ``d`` places have the product ``n - 2 d``, so
    eight multiply-adds become one byte operation.

    Parameters
    ----------
    A : numpy.ndarray
        ``(N, n)`` entries, all -1 or 1.
    B : numpy.ndarray
        ``(n, M)`` entries, all -1 or 1.

    Returns
    -------
    numpy.ndarray
        ``(N, M)`` integers.

    Raises
    ------
    ValueError
        The shapes do not chain, or an entry is not -1 or 1.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> ef.xnor_matmul(np.array([[1, -1, 1]]), np.array([[1], [1], [1]])).tolist()
    [[1]]
    """
    A = _validation.array(A, "A", ndim=2)
    B = _validation.array(B, "B", ndim=2)
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"cannot multiply {A.shape} by {B.shape}")
    if not (np.all(np.abs(A) == 1) and np.all(np.abs(B) == 1)):
        raise ValueError("every entry must be -1 or 1")
    a, b = np.packbits(A > 0, axis=1), np.packbits(B.T > 0, axis=1)
    differ = _POPCOUNT[a[:, None, :] ^ b[None, :, :]].sum(axis=-1)
    return np.asarray(A.shape[1] - 2 * differ, dtype=np.int64)
