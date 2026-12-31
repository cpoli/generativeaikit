"""Standard layers: linear, embedding, normalization, convolution, recurrent cells, MLP.

Every layer takes ``rng`` (a :class:`numpy.random.Generator` or an integer seed) for its
initial weights, so a model built from one generator is reproducible end to end.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.neural.core import ops
from generativeaikit.neural.core.tensor import Array, Tensor
from generativeaikit.neural.systems import functional as F
from generativeaikit.neural.systems.init import init_normal, xavier_uniform
from generativeaikit.neural.systems.module import Module
from generativeaikit.neural.utils import as_rng

__all__ = [
    "BatchNorm",
    "Conv1d",
    "Conv2d",
    "ConvTranspose2d",
    "Dropout",
    "Embedding",
    "GRUCell",
    "LayerNorm",
    "Linear",
    "LSTMCell",
    "MLP",
    "RMSNorm",
    "Upsample",
]

Rng = np.random.Generator | int
Initializer = Callable[[tuple[int, ...], np.random.Generator], Array]

ACTIVATIONS: dict[str, Callable[[Tensor], Tensor]] = {
    "gelu": ops.gelu,
    "relu": ops.relu,
    "sigmoid": ops.sigmoid,
    "silu": ops.silu,
    "tanh": ops.tanh,
}


def _param(data: Array) -> Tensor:
    return Tensor(data, requires_grad=True)


class Linear(Module):
    """``y = x @ weight + bias`` on the last axis.

    Parameters
    ----------
    in_features, out_features : int
        The input and output widths.
    bias : bool
        Whether to add a bias (initialised to zero).
    rng : numpy.random.Generator or int
        Source of the initial weights.
    init : callable
        ``init(shape, rng) -> array`` for the ``(in_features, out_features)`` weight;
        :func:`~generativeaikit.neural.xavier_uniform` by default.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.Linear(4, 2, rng=0)(nn.Tensor(np.ones((3, 4)))).shape
    (3, 2)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        rng: Rng = DEFAULT_SEED,
        init: Initializer = xavier_uniform,
    ) -> None:
        super().__init__()
        _validation.integer(in_features, "in_features", minimum=1)
        _validation.integer(out_features, "out_features", minimum=1)
        self.weight = _param(init((in_features, out_features), as_rng(rng)))
        self.bias = _param(np.zeros(out_features)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        """Apply the layer to ``x`` of shape ``(..., in_features)``.

        Parameters
        ----------
        x : Tensor
            Input, of shape ``(..., in_features)``.

        Returns
        -------
        Tensor
            Output, of shape ``(..., out_features)``.
        """
        return F.linear(x, self.weight, self.bias)


class Embedding(Module):
    """A lookup table: integer ids ``(...)`` to vectors ``(..., dim)``.

    The weight starts as ``N(0, std^2)``; its gradient scatter-adds into the rows used.

    Parameters
    ----------
    num_embeddings : int
        Number of rows, for example the vocabulary size.
    dim : int
        Length of each vector.
    rng : numpy.random.Generator or int, optional
        Generator, or seed, for the initial weights. Defaults to ``DEFAULT_SEED``.
    std : float, default 0.02
        Standard deviation of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.Embedding(10, 3, rng=0)(np.array([[1, 2], [3, 3]])).shape
    (2, 2, 3)
    """

    def __init__(
        self, num_embeddings: int, dim: int, rng: Rng = DEFAULT_SEED, std: float = 0.02
    ) -> None:
        super().__init__()
        _validation.integer(num_embeddings, "num_embeddings", minimum=1)
        _validation.integer(dim, "dim", minimum=1)
        self.weight = _param(init_normal((num_embeddings, dim), as_rng(rng), std))

    def forward(self, ids: Array) -> Tensor:
        """Look up integer ``ids`` in ``[0, num_embeddings)``.

        Parameters
        ----------
        ids : array_like of int
            Row indices, of any shape ``(...)``.

        Returns
        -------
        Tensor
            The selected rows, of shape ``(..., dim)``.

        Raises
        ------
        TypeError
            ``ids`` is not an integer array.
        ValueError
            An id is out of range.
        """
        _validation.array(ids, "ids", kind="iu")
        if ids.size and (ids.min() < 0 or ids.max() >= self.weight.shape[0]):
            raise ValueError(f"ids must be in [0, {self.weight.shape[0]})")
        return self.weight[ids]


class LayerNorm(Module):
    """Layer normalization over the last axis with a learned gain and bias (Ba et al. 2016).

    Parameters
    ----------
    dim : int
        Length of the last axis, which is normalized.
    eps : float, default 1e-5
        Added under the square root, to avoid a division by zero.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> y = nn.LayerNorm(3)(nn.Tensor([[1.0, 2.0, 6.0]]))
    >>> bool(np.isclose(y.data.std(), 1, rtol=1e-6, atol=1e-4))
    True
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        _validation.integer(dim, "dim", minimum=1)
        _validation.positive(eps, "eps")
        self.eps = eps
        self.gain = _param(np.ones(dim))
        self.bias = _param(np.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        """Normalize ``x`` of shape ``(..., dim)``.

        Parameters
        ----------
        x : Tensor
            Input, of shape ``(..., dim)``.

        Returns
        -------
        Tensor
            Same shape as `x`.
        """
        return F.layer_norm(x, self.gain, self.bias, self.eps)


class RMSNorm(Module):
    """Root-mean-square normalization with a learned gain (Zhang & Sennrich 2019).

    Parameters
    ----------
    dim : int
        Length of the last axis, which is normalized.
    eps : float, default 1e-6
        Added under the square root, to avoid a division by zero.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> nn.RMSNorm(2)(nn.Tensor([[3.0, 4.0]])).shape
    (1, 2)
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        _validation.integer(dim, "dim", minimum=1)
        _validation.positive(eps, "eps")
        self.eps = eps
        self.gain = _param(np.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        """Normalize ``x`` of shape ``(..., dim)``.

        Parameters
        ----------
        x : Tensor
            Input, of shape ``(..., dim)``.

        Returns
        -------
        Tensor
            Same shape as `x`.
        """
        return F.rms_norm(x, self.gain, self.eps)


class BatchNorm(Module):
    """Batch normalization over every axis but the channel axis 1 (Ioffe & Szegedy 2015).

    Training mode normalizes with the batch mean and biased variance and moves the
    running averages by ``running = (1 - momentum) running + momentum batch``; evaluation
    mode uses the running averages.

    Parameters
    ----------
    channels : int
        Number of channels, the length of axis 1.
    momentum : float, default 0.1
        Weight of the current batch in the running mean and variance.
    eps : float, default 1e-5
        Added to the variance, to avoid a division by zero.

    Attributes
    ----------
    running_mean : numpy.ndarray
        The running mean of each channel. The running averages are not parameters, so
        ``state_dict`` does not save them.
    running_var : numpy.ndarray
        The running variance of each channel.

    References
    ----------
    S. Ioffe and C. Szegedy, "Batch normalization: accelerating deep network training by
    reducing internal covariate shift", *ICML*, 2015.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> bn = nn.BatchNorm(2)
    >>> y = bn(nn.Tensor(np.random.default_rng(0).normal(3, 2, size=(64, 2, 4, 4))))
    >>> bool(np.allclose(y.data.mean(axis=(0, 2, 3)), 0, atol=1e-12))
    True
    """

    def __init__(self, channels: int, momentum: float = 0.1, eps: float = 1e-5) -> None:
        super().__init__()
        _validation.integer(channels, "channels", minimum=1)
        self.gain = _param(np.ones(channels))
        self.bias = _param(np.zeros(channels))
        self.running_mean = np.zeros(channels)
        self.running_var = np.ones(channels)
        self.momentum = momentum
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        """Normalize ``x`` of shape ``(B, C, ...)``.

        Parameters
        ----------
        x : Tensor
            Input, of shape ``(batch, channels, ...)``.

        Returns
        -------
        Tensor
            Same shape as `x`.
        """
        axes = (0, *range(2, x.ndim))
        shape = (1, -1) + (1,) * (x.ndim - 2)
        if self.training:
            mu = x.mean(axis=axes, keepdims=True)
            centred = x - mu
            var = (centred * centred).mean(axis=axes, keepdims=True)
            m = self.momentum
            self.running_mean = (1 - m) * self.running_mean + m * mu.data.reshape(-1)
            self.running_var = (1 - m) * self.running_var + m * var.data.reshape(-1)
        else:
            centred = x - self.running_mean.reshape(shape)
            var = Tensor(self.running_var.reshape(shape))
        y = centred / (var + self.eps) ** 0.5
        return y * self.gain.reshape(*shape) + self.bias.reshape(*shape)


def _im2col(x: Tensor, kh: int, kw: int, stride: tuple[int, int], pad: tuple[int, int]) -> Tensor:
    """Patches of ``x (B, C, H, W)`` as rows ``(B, OH, OW, C * kh * kw)``.

    The VJP (col2im) adds each kernel offset's slice of the gradient back into place.
    """
    B, C, H, W = x.shape
    (sh, sw), (ph, pw) = stride, pad
    OH, OW = (H + 2 * ph - kh) // sh + 1, (W + 2 * pw - kw) // sw + 1
    if OH < 1 or OW < 1:
        raise ValueError(f"kernel ({kh}, {kw}) is larger than the padded input {x.shape}")
    xp = np.pad(x.data, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    windows = sliding_window_view(xp, (kh, kw), axis=(2, 3))[:, :, ::sh, ::sw][:, :, :OH, :OW]
    cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(B, OH, OW, C * kh * kw)

    def vjp(g: Array) -> tuple[Array]:
        return (_fold(g, (B, C, H, W), kh, kw, stride, pad),)

    return Tensor.from_op(cols, (x,), vjp)


def _fold(
    cols: Array,
    shape: tuple[int, int, int, int],
    kh: int,
    kw: int,
    stride: tuple[int, int],
    pad: tuple[int, int],
) -> Array:
    """The adjoint of :func:`_im2col`: add patches back into an array of ``shape``."""
    B, C, H, W = shape
    (sh, sw), (ph, pw) = stride, pad
    OH, OW = cols.shape[1:3]
    patches = cols.reshape(B, OH, OW, C, kh, kw).transpose(0, 3, 1, 2, 4, 5)
    out = np.zeros((B, C, H + 2 * ph, W + 2 * pw), dtype=cols.dtype)
    for i in range(kh):
        for j in range(kw):
            out[:, :, i : i + sh * OH : sh, j : j + sw * OW : sw] += patches[..., i, j]
    return out[:, :, ph : ph + H, pw : pw + W]


def _conv2d(
    x: Tensor, weight: Tensor, bias: Tensor | None, stride: tuple[int, int], pad: tuple[int, int]
) -> Tensor:
    O, C, kh, kw = weight.shape
    if x.ndim != 4 or x.shape[1] != C:
        raise ValueError(f"expected input (B, {C}, H, W), not {x.shape}")
    cols = _im2col(x, kh, kw, stride, pad)
    out = F.linear(cols, weight.reshape(O, C * kh * kw).transpose(), bias)
    return out.transpose(0, 3, 1, 2)


class Conv2d(Module):
    """2-D cross-correlation by im2col: one matrix product over all patches.

    Input ``(B, C_in, H, W)``, weight ``(C_out, C_in, k, k)``, output
    ``(B, C_out, (H + 2p - k) // s + 1, (W + 2p - k) // s + 1)``.

    Parameters
    ----------
    in_channels, out_channels : int
        Number of channels of the input and of the output.
    kernel_size : int
        Side of the square kernel.
    stride : int, default 1
        Step of the kernel over the input.
    padding : int, default 0
        Zeros added on each side of the input.
    bias : bool, default True
        Add a learned bias per output channel.
    rng : numpy.random.Generator or int, optional
        Generator, or seed, for the initial weights. Defaults to ``DEFAULT_SEED``.

    References
    ----------
    K. Chellapilla, S. Puri and P. Simard, "High performance convolutional neural networks
    for document processing", *IWFHR*, 2006 (the unrolling); Y. LeCun et al.,
    "Gradient-based learning applied to document recognition", *Proc. IEEE*, 1998.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.Conv2d(3, 8, 3, padding=1, rng=0)(nn.Tensor(np.zeros((2, 3, 5, 5)))).shape
    (2, 8, 5, 5)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
        rng: Rng = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(in_channels, "in_channels", minimum=1)
        _validation.integer(out_channels, "out_channels", minimum=1)
        _validation.integer(kernel_size, "kernel_size", minimum=1)
        _validation.integer(stride, "stride", minimum=1)
        _validation.integer(padding, "padding")
        self.stride, self.padding = stride, padding
        shape = (out_channels, in_channels, kernel_size, kernel_size)
        self.weight = _param(xavier_uniform(shape, as_rng(rng)))
        self.bias = _param(np.zeros(out_channels)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        """Convolve ``x`` of shape ``(B, C_in, H, W)``.

        Parameters
        ----------
        x : Tensor
            Input, of shape ``(batch, in_channels, height, width)``.

        Returns
        -------
        Tensor
            Output, of shape ``(batch, out_channels, H, W)``, where
            ``H = (height + 2 * padding - kernel_size) // stride + 1`` and likewise for ``W``.
        """
        s, p = self.stride, self.padding
        return _conv2d(x, self.weight, self.bias, (s, s), (p, p))


class ConvTranspose2d(Module):
    """Transposed convolution: the adjoint of :class:`Conv2d`, which upsamples by ``stride``.

    Input ``(B, C_in, H, W)``, weight ``(C_in, C_out, k, k)``, output
    ``(B, C_out, (H - 1) s - 2p + k, (W - 1) s - 2p + k)``. Each input entry adds a scaled
    copy of the kernel to the output; a kernel size that the stride does not divide
    overlaps unevenly and leaves checkerboard artefacts (Odena, Dumoulin & Olah 2016),
    which :class:`Upsample` followed by :class:`Conv2d` avoids.

    Parameters
    ----------
    in_channels, out_channels : int
        Number of channels of the input and of the output.
    kernel_size : int
        Side of the square kernel.
    stride : int, default 1
        Spacing of the input entries in the output.
    padding : int, default 0
        Entries cropped from each side of the output.
    bias : bool, default True
        Add a learned bias per output channel.
    rng : numpy.random.Generator or int, optional
        Generator, or seed, for the initial weights. Defaults to ``DEFAULT_SEED``.

    References
    ----------
    M. D. Zeiler, D. Krishnan, G. W. Taylor and R. Fergus, "Deconvolutional networks",
    *CVPR*, 2010; V. Dumoulin and F. Visin, "A guide to convolution arithmetic for deep
    learning", arXiv:1603.07285, 2016, ch. 4.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> up = nn.ConvTranspose2d(3, 8, 4, stride=2, padding=1, rng=0)
    >>> up(nn.Tensor(np.zeros((2, 3, 5, 5)))).shape
    (2, 8, 10, 10)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
        rng: Rng = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(in_channels, "in_channels", minimum=1)
        _validation.integer(out_channels, "out_channels", minimum=1)
        _validation.integer(kernel_size, "kernel_size", minimum=1)
        _validation.integer(stride, "stride", minimum=1)
        _validation.integer(padding, "padding")
        self.stride, self.padding = stride, padding
        shape = (in_channels, out_channels, kernel_size, kernel_size)
        self.weight = _param(xavier_uniform(shape, as_rng(rng)))
        self.bias = _param(np.zeros(out_channels)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        """Upsample ``x`` of shape ``(B, C_in, H, W)``.

        Parameters
        ----------
        x : Tensor
            Input, of shape ``(batch, in_channels, height, width)``.

        Returns
        -------
        Tensor
            Output, of shape ``(batch, out_channels, H, W)``, where
            ``H = (height - 1) * stride - 2 * padding + kernel_size`` and likewise for ``W``.
        """
        C, O, k, _ = self.weight.shape
        if x.ndim != 4 or x.shape[1] != C:
            raise ValueError(f"expected input (B, {C}, H, W), not {x.shape}")
        s, p = self.stride, self.padding
        H, W = ((n - 1) * s - 2 * p + k for n in x.shape[2:])
        if H < 1 or W < 1:
            raise ValueError(f"padding {p} leaves no output for input {x.shape}")
        cols = F.linear(x.transpose(0, 2, 3, 1), self.weight.reshape(C, O * k * k))
        folded = _fold(cols.data, (x.shape[0], O, H, W), k, k, (s, s), (p, p))

        def vjp(g: Array) -> tuple[Array]:
            return (_im2col(Tensor(g), k, k, (s, s), (p, p)).data,)

        out = Tensor.from_op(folded, (cols,), vjp)
        return out if self.bias is None else out + self.bias.reshape(1, O, 1, 1)


class Conv1d(Module):
    """1-D cross-correlation over ``(B, C_in, L)``: a :class:`Conv2d` with height 1.

    Parameters
    ----------
    in_channels, out_channels : int
        Number of channels of the input and of the output.
    kernel_size : int
        Length of the kernel.
    stride : int, default 1
        Step of the kernel over the input.
    padding : int, default 0
        Zeros added on each side of the input.
    bias : bool, default True
        Add a learned bias per output channel.
    rng : numpy.random.Generator or int, optional
        Generator, or seed, for the initial weights. Defaults to ``DEFAULT_SEED``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.Conv1d(2, 4, 3, stride=2, rng=0)(nn.Tensor(np.zeros((1, 2, 9)))).shape
    (1, 4, 4)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
        rng: Rng = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(in_channels, "in_channels", minimum=1)
        _validation.integer(out_channels, "out_channels", minimum=1)
        _validation.integer(kernel_size, "kernel_size", minimum=1)
        _validation.integer(stride, "stride", minimum=1)
        _validation.integer(padding, "padding")
        self.stride, self.padding = stride, padding
        shape = (out_channels, in_channels, kernel_size)
        self.weight = _param(xavier_uniform(shape, as_rng(rng)))
        self.bias = _param(np.zeros(out_channels)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        """Convolve ``x`` of shape ``(B, C_in, L)``.

        Parameters
        ----------
        x : Tensor
            Input, of shape ``(batch, in_channels, length)``.

        Returns
        -------
        Tensor
            Output, of shape ``(batch, out_channels, L)``, where
            ``L = (length + 2 * padding - kernel_size) // stride + 1``.
        """
        if x.ndim != 3:
            raise ValueError(f"expected input (B, C, L), not {x.shape}")
        O, C, k = self.weight.shape
        x4 = x.reshape(x.shape[0], x.shape[1], 1, x.shape[2])
        w4 = self.weight.reshape(O, C, 1, k)
        out = _conv2d(x4, w4, self.bias, (1, self.stride), (0, self.padding))
        return out.reshape(out.shape[0], O, out.shape[3])


class Upsample(Module):
    """Nearest-neighbour upsampling by an integer ``scale`` (see :func:`upsample`).

    Followed by a :class:`Conv2d`, it replaces a transposed convolution without its
    checkerboard artefacts (Odena, Dumoulin & Olah, *Distill*, 2016).

    Parameters
    ----------
    scale : int
        Number of times each entry is repeated along every spatial axis.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.Upsample(2)(nn.Tensor(np.zeros((1, 1, 3, 3)))).shape
    (1, 1, 6, 6)
    """

    def __init__(self, scale: int) -> None:
        super().__init__()
        _validation.integer(scale, "scale", minimum=1)
        self.scale = scale

    def forward(self, x: Tensor) -> Tensor:
        """Upsample ``x`` of shape ``(B, C, *spatial)``.

        Parameters
        ----------
        x : Tensor
            Input, of shape ``(batch, channels, *spatial)``.

        Returns
        -------
        Tensor
            Output, with every spatial axis `scale` times longer.
        """
        return F.upsample(x, self.scale)


class Dropout(Module):
    """Inverted dropout in training mode, the identity in evaluation mode.

    Parameters
    ----------
    p : float
        Probability of zeroing an entry, in ``[0, 1)``.
    rng : numpy.random.Generator or int, optional
        Generator, or seed, for the masks. Defaults to ``DEFAULT_SEED``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> drop = nn.Dropout(0.5, rng=0).eval()
    >>> drop(nn.Tensor(np.ones(3))).data
    array([1., 1., 1.])
    """

    def __init__(self, p: float, rng: Rng = DEFAULT_SEED) -> None:
        super().__init__()
        _validation.probability(p, "p")
        if p == 1:
            raise ValueError("dropout probability must be below 1")
        self.p = p
        self.rng = as_rng(rng)

    def forward(self, x: Tensor) -> Tensor:
        """Drop entries of ``x`` (training mode only).

        Parameters
        ----------
        x : Tensor
            Input, of any shape.

        Returns
        -------
        Tensor
            Same shape as `x`; in evaluation mode, `x` itself.
        """
        return ops.dropout(x, self.p, self.rng) if self.training else x


class LSTMCell(Module):
    """One step of a long short-term memory cell; gates in the order i, f, g, o.

    ``c' = f * c + i * g`` and ``h' = o * tanh(c')``, with ``i, f, o`` sigmoids and ``g`` a
    tanh of ``x W_x + h W_h + b``. The forget-gate bias starts at 1 (Jozefowicz et al. 2015).

    Parameters
    ----------
    input_size : int
        Length of the input vector at each step.
    hidden_size : int
        Length of the hidden state.
    rng : numpy.random.Generator or int, optional
        Generator, or seed, for the initial weights. Defaults to ``DEFAULT_SEED``.

    References
    ----------
    S. Hochreiter and J. Schmidhuber, "Long short-term memory", *Neural Computation*
    9(8), 1997; F. A. Gers, J. Schmidhuber and F. Cummins, "Learning to forget", *Neural
    Computation* 12(10), 2000.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> h, c = nn.LSTMCell(3, 5, rng=0)(nn.Tensor(np.ones((2, 3))))
    >>> h.shape, c.shape
    ((2, 5), (2, 5))
    """

    def __init__(self, input_size: int, hidden_size: int, rng: Rng = DEFAULT_SEED) -> None:
        super().__init__()
        _validation.integer(input_size, "input_size", minimum=1)
        _validation.integer(hidden_size, "hidden_size", minimum=1)
        gen = as_rng(rng)
        H = hidden_size
        self.hidden_size = H
        self.weight_x = _param(xavier_uniform((input_size, 4 * H), gen))
        self.weight_h = _param(xavier_uniform((H, 4 * H), gen))
        bias = np.zeros(4 * H)
        bias[H : 2 * H] = 1.0
        self.bias = _param(bias)

    def forward(
        self, x: Tensor, state: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        """Advance ``(h, c)`` (zeros by default) by one input ``x`` of shape ``(B, in)``.

        Parameters
        ----------
        x : Tensor
            Input at this step, of shape ``(batch, input_size)``.
        state : tuple of Tensor, optional
            Hidden and cell states ``(h, c)`` of the previous step. The default is zeros.

        Returns
        -------
        h, c : Tensor
            The new states, each of shape ``(batch, hidden_size)``.
        """
        H = self.hidden_size
        if state is None:
            zeros = Tensor(np.zeros((x.shape[0], H)))
            state = (zeros, zeros)
        h, c = state
        z = F.linear(x, self.weight_x, self.bias) + F.linear(h, self.weight_h)
        i = ops.sigmoid(z[:, :H])
        f = ops.sigmoid(z[:, H : 2 * H])
        g = ops.tanh(z[:, 2 * H : 3 * H])
        o = ops.sigmoid(z[:, 3 * H :])
        c = f * c + i * g
        return o * ops.tanh(c), c


class GRUCell(Module):
    """One step of a gated recurrent unit.

    ``r, z = sigmoid(.)``, ``n = tanh(x W_n + b_n + r * (h U_n + c_n))`` and
    ``h' = (1 - z) * n + z * h``.

    Parameters
    ----------
    input_size : int
        Length of the input vector at each step.
    hidden_size : int
        Length of the hidden state.
    rng : numpy.random.Generator or int, optional
        Generator, or seed, for the initial weights. Defaults to ``DEFAULT_SEED``.

    References
    ----------
    K. Cho et al., "Learning phrase representations using RNN encoder-decoder for
    statistical machine translation", *EMNLP*, 2014, eqs. 5-8.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.GRUCell(3, 4, rng=0)(nn.Tensor(np.ones((2, 3)))).shape
    (2, 4)
    """

    def __init__(self, input_size: int, hidden_size: int, rng: Rng = DEFAULT_SEED) -> None:
        super().__init__()
        _validation.integer(input_size, "input_size", minimum=1)
        _validation.integer(hidden_size, "hidden_size", minimum=1)
        gen = as_rng(rng)
        H = hidden_size
        self.hidden_size = H
        self.weight_x = _param(xavier_uniform((input_size, 3 * H), gen))
        self.weight_h = _param(xavier_uniform((H, 3 * H), gen))
        self.bias_x = _param(np.zeros(3 * H))
        self.bias_h = _param(np.zeros(3 * H))

    def forward(self, x: Tensor, h: Tensor | None = None) -> Tensor:
        """Advance ``h`` (zeros by default) by one input ``x`` of shape ``(B, in)``.

        Parameters
        ----------
        x : Tensor
            Input at this step, of shape ``(batch, input_size)``.
        h : Tensor, optional
            Hidden state of the previous step. The default is zeros.

        Returns
        -------
        Tensor
            The new hidden state, of shape ``(batch, hidden_size)``.
        """
        H = self.hidden_size
        if h is None:
            h = Tensor(np.zeros((x.shape[0], H)))
        zx = F.linear(x, self.weight_x, self.bias_x)
        zh = F.linear(h, self.weight_h, self.bias_h)
        r = ops.sigmoid(zx[:, :H] + zh[:, :H])
        z = ops.sigmoid(zx[:, H : 2 * H] + zh[:, H : 2 * H])
        n = ops.tanh(zx[:, 2 * H :] + r * zh[:, 2 * H :])
        return (1.0 - z) * n + z * h


class MLP(Module):
    """Linear layers of the given ``sizes`` with an activation between them (not after).

    Parameters
    ----------
    sizes : sequence of int
        Widths from input to output, at least two.
    activation : {"gelu", "relu", "sigmoid", "silu", "tanh"}, default "gelu"
        Function applied after every layer but the last.
    rng : numpy.random.Generator or int, optional
        Generator, or seed, for the initial weights. Defaults to ``DEFAULT_SEED``.
    bias : bool, default True
        Add a learned bias in every layer.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> mlp = nn.MLP([2, 16, 1], activation="tanh", rng=0)
    >>> mlp(nn.Tensor(np.zeros((5, 2)))).shape, mlp.num_parameters()
    ((5, 1), 65)
    """

    def __init__(
        self,
        sizes: Sequence[int],
        activation: str = "gelu",
        rng: Rng = DEFAULT_SEED,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if len(sizes) < 2:
            raise ValueError("an MLP needs at least an input and an output size")
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")
        gen = as_rng(rng)
        self.activation = activation
        self.layers = [
            Linear(a, b, bias=bias, rng=gen) for a, b in zip(sizes[:-1], sizes[1:], strict=True)
        ]

    def forward(self, x: Tensor) -> Tensor:
        """Apply the stack to ``x`` of shape ``(..., sizes[0])``.

        Parameters
        ----------
        x : Tensor
            Input, of shape ``(..., sizes[0])``.

        Returns
        -------
        Tensor
            Output, of shape ``(..., sizes[-1])``.
        """
        act = ACTIVATIONS[self.activation]
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = act(x)
        return x
