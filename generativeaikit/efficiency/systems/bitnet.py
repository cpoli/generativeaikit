"""BitNet b1.58: ternary weights and 8-bit activations, trained straight through."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.efficiency.core.base import Quantized
from generativeaikit.efficiency.systems.quantization import absmax_quantize
from generativeaikit.efficiency.utils.lm import copy_model
from generativeaikit.efficiency.utils.modules import get_submodule, linear_layers, set_submodule

__all__ = ["BitLinear", "bitnet", "straight_through", "ternary_quantize"]

Array = npt.NDArray[Any]

EPS = 1e-8


def ternary_quantize(W: Array) -> Quantized:
    """``RoundClip(W / (gamma + eps), -1, 1)`` with the absmean scale ``gamma = mean|W|``.

    Every weight becomes ``-1``, ``0`` or ``+1`` times one scale: ``log2 3 = 1.58`` bits.

    Parameters
    ----------
    W : numpy.ndarray
        Weights of any shape; one scale serves the whole array.

    Returns
    -------
    Quantized
        Codes in ``{-1, 0, 1}`` with ``scale = gamma`` and ``zero = 0``. ``bits`` is 2, the
        whole bits that hold one code.

    References
    ----------
    Ma, Wang, Ma, Wang, Wang, Huang, Dong, Wang, Xue and Wei, *The Era of 1-bit LLMs: All
    Large Language Models are in 1.58 Bits*, arXiv:2402.17764, 2024, equations 1-3.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> t = ef.ternary_quantize(np.array([0.1, -2.0, 0.6, 1.3]))
    >>> t.q.tolist(), float(t.scale)
    ([0, -1, 1, 1], 1.0)
    """
    W = _validation.array(W, "W")
    gamma = np.mean(np.abs(W)) if W.size else 0.0
    q = np.clip(np.round(W / (gamma + EPS)), -1, 1).astype(np.int64)
    return Quantized(q=q, scale=np.asarray(gamma), zero=np.asarray(0.0), bits=2)


def straight_through(x: nn.Tensor, value: Array) -> nn.Tensor:
    """A tensor that equals ``value`` forward and passes ``x``'s gradient unchanged.

    ``x + stop_gradient(value - x)``: the straight-through estimator of Bengio, Léonard
    and Courville (2013) for a rounding step whose true derivative is zero almost
    everywhere.

    Parameters
    ----------
    x : generativeaikit.neural.Tensor
        The latent tensor that receives the gradient.
    value : numpy.ndarray
        The value to use in the forward pass, the shape of ``x``.

    Returns
    -------
    generativeaikit.neural.Tensor
        A tensor holding ``value`` whose gradient flows to ``x`` as if it were ``x``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> w = nn.Tensor(np.array([0.4, 1.6]), requires_grad=True)
    >>> y = ef.straight_through(w, np.round(w.data))
    >>> (y * 3.0).sum().backward()
    >>> y.data.tolist(), w.grad.tolist()
    ([0.0, 2.0], [3.0, 3.0])
    """
    return x + nn.Tensor(np.asarray(value) - x.data)


class BitLinear(nn.Module):
    """A linear layer with ternary weights and per-token absmax activations.

    Forward: ``y = Q_b(x) Q_t(W) + bias``; the latent full-precision ``W`` is what the
    optimizer updates, through :func:`straight_through`.

    Parameters
    ----------
    n_in, n_out : int
        Input and output sizes.
    bias : bool
        Add a (full-precision) bias.
    bits : int
        Activation bits ``b``, 2 to 16.
    rng : int or numpy.random.Generator
        Seed of the initial latent weights.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> layer = ef.BitLinear(4, 2, rng=0)
    >>> np.unique(layer.ternary().q).tolist()
    [-1, 0, 1]
    """

    def __init__(
        self, n_in: int, n_out: int, bias: bool = False, bits: int = 8, rng: Any = 0
    ) -> None:
        super().__init__()
        base = nn.Linear(n_in, n_out, bias=bias, rng=rng)
        self.weight = base.weight
        self.bias = base.bias
        _validation.integer(bits, "bits", minimum=2)
        self.bits = bits

    @classmethod
    def from_linear(cls, layer: nn.Linear, bits: int = 8) -> BitLinear:
        """A BitLinear whose latent weights start from a copy of ``layer``'s.

        Parameters
        ----------
        layer : generativeaikit.neural.Linear
            The full-precision layer; it is not modified.
        bits : int
            Activation bits.

        Returns
        -------
        BitLinear
            A layer of the same sizes, with a bias if ``layer`` has one.
        """
        n_in, n_out = layer.weight.shape
        new = cls(n_in, n_out, bias=layer.bias is not None, bits=bits)
        new.weight.data = layer.weight.data.copy()
        if layer.bias is not None and new.bias is not None:
            new.bias.data = layer.bias.data.copy()
        return new

    def ternary(self) -> Quantized:
        """The ternary weights that the forward pass uses now.

        Returns
        -------
        Quantized
            :func:`ternary_quantize` of the ``(n_in, n_out)`` latent weights.
        """
        return ternary_quantize(self.weight.data)

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Multiply the quantized input by the ternary weights.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(..., n_in)`` activations, quantized with one absmax scale per row.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(..., n_out)`` outputs.
        """
        xq = straight_through(x, absmax_quantize(x.data, self.bits, axis=-1).dequantize())
        wq = straight_through(self.weight, self.ternary().dequantize())
        y = xq @ wq
        return y if self.bias is None else y + self.bias


def bitnet(model: nn.Module, layers: Sequence[str] | None = None, bits: int = 8) -> nn.Module:
    """A copy of ``model`` with its Linear layers replaced by :class:`BitLinear`.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        The model to convert; it is not modified.
    layers : sequence of str, optional
        Dotted names of the layers to replace; by default every
        :class:`~generativeaikit.neural.Linear`.
    bits : int
        Activation bits of every new layer.

    Returns
    -------
    generativeaikit.neural.Module
        The converted copy. Its latent weights start from the model's, and it needs
        training to recover the accuracy that the ternary rounding costs.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> m = ef.bitnet(nn.MLP([3, 4, 2], rng=0))
    >>> [type(layer).__name__ for layer in m.layers]
    ['BitLinear', 'BitLinear']
    """
    work = copy_model(model)
    names = [n for n, _ in linear_layers(work)] if layers is None else list(layers)
    for name in names:
        layer = get_submodule(work, name)
        if not isinstance(layer, nn.Linear):
            raise TypeError(f"{name!r} is a {type(layer).__name__}, not a Linear")
        set_submodule(work, name, BitLinear.from_linear(layer, bits))
    return work
