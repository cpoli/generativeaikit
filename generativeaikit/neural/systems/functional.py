"""Fused layer primitives: one tape node each, with a hand-written VJP.

The layers in :mod:`generativeaikit.neural.systems.layers` could be composed from the elementwise
ops alone, but at the sizes of this kit the time goes on many small NumPy calls (PLAN.md,
Baseline). Fusing a layer norm or an attention head into one node removes most of them;
each fused VJP is checked against :func:`~generativeaikit.neural.gradcheck` in the tests.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from generativeaikit.neural.core.tensor import Array, Tensor
from generativeaikit.neural.utils import recycled_empty, threaded_slices

__all__ = [
    "avg_pool",
    "layer_norm",
    "linear",
    "rms_norm",
    "scaled_dot_product_attention",
    "upsample",
]


def _data(t: Tensor | None) -> Array | None:
    return None if t is None else t.data


def _needs(t: Tensor | None) -> bool:
    return t is not None and t.requires_grad


def linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """``x @ weight + bias`` over the last axis of ``x``, as one 2-D matrix product.

    Parameters
    ----------
    x : Tensor
        Shape ``(..., in_features)``.
    weight : Tensor
        Shape ``(in_features, out_features)``.
    bias : Tensor, optional
        Shape ``(out_features,)``.

    Returns
    -------
    Tensor
        Shape ``(..., out_features)``.

    Raises
    ------
    ValueError
        The shapes do not match.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.linear(nn.Tensor(np.ones((2, 5, 3))), nn.Tensor(np.ones((3, 4)))).shape
    (2, 5, 4)
    """
    if weight.ndim != 2 or x.ndim < 1 or x.shape[-1] != weight.shape[0]:
        raise ValueError(f"linear cannot map input {x.shape} with weight {weight.shape}")
    if bias is not None and bias.shape != (weight.shape[1],):
        raise ValueError(f"bias must have shape ({weight.shape[1]},), not {bias.shape}")
    lead = x.shape[:-1]
    x2 = x.data.reshape(-1, weight.shape[0])
    dtype = np.result_type(x2, weight.data)
    out = np.matmul(x2, weight.data, out=recycled_empty((x2.shape[0], weight.shape[1]), dtype))
    if bias is not None:
        out += bias.data
    nx, nw, nb = _needs(x), _needs(weight), _needs(bias)

    def vjp(g: Array) -> tuple[Array | None, Array | None, Array | None]:
        g2 = g.reshape(-1, weight.shape[1])
        dx = None
        if nx:
            dx = recycled_empty(x2.shape, np.result_type(g2, weight.data))
            np.matmul(g2, weight.data.T, out=dx)
        return (
            None if dx is None else dx.reshape(x.shape),
            x2.T @ g2 if nw else None,
            np.ones(g2.shape[0], dtype=g2.dtype) @ g2 if nb else None,
        )

    return Tensor.from_op(out.reshape(*lead, weight.shape[1]), (x, weight, bias), vjp)


def layer_norm(
    x: Tensor, gain: Tensor | None = None, bias: Tensor | None = None, eps: float = 1e-5
) -> Tensor:
    """Normalize the last axis to zero mean and unit variance, then scale and shift.

    ``y = (x - mean) / sqrt(var + eps) * gain + bias``, with the biased variance.

    Parameters
    ----------
    x : Tensor
        Input, of shape ``(..., dim)``.
    gain : Tensor, optional
        Learned scale, of shape ``(dim,)``. The default applies none.
    bias : Tensor, optional
        Learned shift, of shape ``(dim,)``. The default applies none.
    eps : float, default 1e-5
        Added to the variance, to avoid a division by zero.

    Returns
    -------
    Tensor
        Same shape as `x`.

    References
    ----------
    J. L. Ba, J. R. Kiros and G. E. Hinton, "Layer normalization", arXiv:1607.06450, 2016.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> y = nn.layer_norm(nn.Tensor([[1.0, 2.0, 3.0]]))
    >>> bool(np.isclose(y.data.mean(), 0, atol=1e-12))
    True
    """
    D = x.shape[-1]
    x2 = np.ascontiguousarray(x.data).reshape(-1, D)
    n = x2.shape[0]
    g_ = _data(gain)
    b_ = _data(bias)
    xhat = recycled_empty(x2.shape, x2.dtype)
    inv = np.empty((n, 1), dtype=x2.dtype)
    out = xhat if g_ is None and b_ is None else recycled_empty(x2.shape, x2.dtype)

    def forward(r: slice) -> None:
        xr, hr = x2[r], xhat[r]
        np.subtract(xr, xr.mean(axis=-1, keepdims=True), out=hr)
        ir = inv[r]
        ir[...] = 1.0 / np.sqrt((hr * hr).mean(axis=-1, keepdims=True) + eps)
        hr *= ir
        if out is not xhat:
            o = out[r]
            if g_ is None:
                np.copyto(o, hr)
            else:
                np.multiply(hr, g_, out=o)
            if b_ is not None:
                o += b_

    threaded_slices(forward, n, x2.size)
    nx, ng, nb = _needs(x), _needs(gain), _needs(bias)

    def vjp(g: Array) -> tuple[Array | None, Array | None, Array | None]:
        g2 = np.ascontiguousarray(g).reshape(n, D)
        ones = np.ones(n, dtype=g2.dtype)
        dx = recycled_empty(x2.shape, x2.dtype) if nx else None

        def backward(r: slice) -> None:
            assert dx is not None
            dh = dx[r]
            if g_ is None:
                np.copyto(dh, g2[r])
            else:
                np.multiply(g2[r], g_, out=dh)
            hr = xhat[r]
            c2 = (dh * hr).mean(axis=-1, keepdims=True)
            dh -= dh.mean(axis=-1, keepdims=True)
            dh -= hr * c2
            dh *= inv[r]

        if nx:
            threaded_slices(backward, n, x2.size)
        return (
            None if dx is None else dx.reshape(x.shape),
            ones @ np.multiply(g2, xhat, out=recycled_empty(g2.shape, g2.dtype)) if ng else None,
            ones @ g2 if nb else None,
        )

    return Tensor.from_op(out.reshape(x.shape), (x, gain, bias), vjp)


def rms_norm(x: Tensor, gain: Tensor | None = None, eps: float = 1e-6) -> Tensor:
    """Divide the last axis by its root mean square, then scale: no centring, no bias.

    ``y = x / sqrt(mean(x^2) + eps) * gain``.

    Parameters
    ----------
    x : Tensor
        Input, of shape ``(..., dim)``.
    gain : Tensor, optional
        Learned scale, of shape ``(dim,)``. The default applies none.
    eps : float, default 1e-6
        Added to the mean square, to avoid a division by zero.

    Returns
    -------
    Tensor
        Same shape as `x`.

    References
    ----------
    B. Zhang and R. Sennrich, "Root mean square layer normalization", *NeurIPS*, 2019.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> y = nn.rms_norm(nn.Tensor([[3.0, -3.0]]), eps=0.0)
    >>> y.data
    array([[ 1., -1.]])
    """
    inv = 1.0 / np.sqrt((x.data * x.data).mean(axis=-1, keepdims=True) + eps)
    xhat = x.data * inv
    g_ = _data(gain)
    out = xhat if g_ is None else xhat * g_
    lead = tuple(range(x.ndim - 1))
    nx, ng = _needs(x), _needs(gain)

    def vjp(g: Array) -> tuple[Array | None, Array | None]:
        dxhat = g if g_ is None else g * g_
        dx = inv * (dxhat - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)) if nx else None
        return dx, (g * xhat).sum(axis=lead) if ng else None

    return Tensor.from_op(out, (x, gain), vjp)


def scaled_dot_product_attention(
    q: Tensor, k: Tensor, v: Tensor, mask: npt.ArrayLike | None = None
) -> Tensor:
    """``softmax(q k^T / sqrt(d) masked) v``, fused into one node.

    Parameters
    ----------
    q : Tensor
        Queries, shape ``(..., T, d)``.
    k, v : Tensor
        Keys and values, shape ``(..., S, d)`` and ``(..., S, d_v)``.
    mask : array_like of bool, optional
        Broadcasts to ``(..., T, S)``; ``True`` blocks that query-key pair. Every query
        must keep at least one key.

    Returns
    -------
    Tensor
        Shape ``(..., T, d_v)``.

    Raises
    ------
    ValueError
        The mask blocks every key of some query.

    Notes
    -----
    With ``P = softmax(S)`` and output gradient ``G``: ``dV = P^T G``, ``dP = G V^T``,
    ``dS = P * (dP - rowsum(G * O))``, ``dQ = dS K / sqrt(d)``, ``dK = dS^T Q / sqrt(d)``.

    References
    ----------
    A. Vaswani et al., "Attention is all you need", *NeurIPS*, 2017, eq. 1; T. Dao et al.,
    "FlashAttention: fast and memory-efficient exact attention with IO-awareness",
    *NeurIPS*, 2022, appendix B.2 (the ``rowsum(G * O)`` identity).

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> q = k = v = nn.Tensor(np.eye(2)[None])
    >>> nn.scaled_dot_product_attention(q, k, v, mask=~np.eye(2, dtype=bool)).data
    array([[[1., 0.],
            [0., 1.]]])
    """
    out, back = _attend(q.data, k.data, v.data, mask)
    nq, nk, nv = _needs(q), _needs(k), _needs(v)
    return Tensor.from_op(out, (q, k, v), lambda g: back(g, nq, nk, nv))


AttendBackward = Callable[[Array, bool, bool, bool], tuple[Array | None, ...]]


def _attend(
    q: Array, k: Array, v: Array, mask: npt.ArrayLike | None
) -> tuple[Array, AttendBackward]:
    """The arrays of :func:`scaled_dot_product_attention` and its pullback.

    The leading (batch, head) axes are split across threads; every slice runs the same
    NumPy calls, so the result does not depend on the split.
    """
    lead = q.shape[:-2]
    if k.shape[:-2] != lead or v.shape[:-2] != lead or k.shape[-2] != v.shape[-2]:
        raise ValueError(f"attention shapes do not match: q {q.shape}, k {k.shape}, v {v.shape}")
    if k.shape[-1] != q.shape[-1]:
        raise ValueError(f"q {q.shape} and k {k.shape} need the same feature size")
    T, d = q.shape[-2:]
    S, dv = v.shape[-2:]
    scale = 1.0 / np.sqrt(d)
    q3, k3, v3 = (np.ascontiguousarray(a).reshape(-1, *a.shape[-2:]) for a in (q, k, v))
    n = q3.shape[0]
    m3: Array | None = None
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.all(axis=-1).any():
            raise ValueError("the mask blocks every key of some query")
        m3 = np.broadcast_to(m, (*lead, T, S)).reshape(-1, T, S)
    p = recycled_empty((n, T, S), q3.dtype)
    out = recycled_empty((n, T, dv), q3.dtype)

    def forward(r: slice) -> None:
        # BLAS takes contiguous operands; a transposed view drops matmul onto a slow path
        sr = np.matmul(q3[r] * scale, np.ascontiguousarray(k3[r].transpose(0, 2, 1)), out=p[r])
        if m3 is not None:
            np.copyto(sr, -np.inf, where=m3[r])
        sr -= sr.max(axis=-1, keepdims=True)
        np.exp(sr, out=sr)
        sr *= 1.0 / sr.sum(axis=-1, keepdims=True)
        np.matmul(sr, v3[r], out=out[r])

    threaded_slices(forward, n, n * T * S)

    def back(g: Array, nq: bool, nk: bool, nv: bool) -> tuple[Array | None, ...]:
        g3 = np.ascontiguousarray(g).reshape(n, T, dv)
        dq = recycled_empty(q3.shape, q3.dtype) if nq else None
        dk = recycled_empty(k3.shape, k3.dtype) if nk else None
        dvv = recycled_empty(v3.shape, v3.dtype) if nv else None

        def backward(r: slice) -> None:
            pr, gr = p[r], g3[r]
            if dvv is not None:
                np.matmul(pr.transpose(0, 2, 1), gr, out=dvv[r])
            ds = recycled_empty(pr.shape, np.result_type(gr, v3))
            np.matmul(gr, np.ascontiguousarray(v3[r].transpose(0, 2, 1)), out=ds)
            # rowsum(dP * P) = rowsum(G * O): a (T, d_v) product, not (T, S) (Dao 2022)
            ds -= (gr * out[r]).sum(axis=-1, keepdims=True)
            ds *= pr
            ds *= scale
            if dq is not None:
                np.matmul(ds, k3[r], out=dq[r])
            if dk is not None:
                np.matmul(ds.transpose(0, 2, 1), q3[r], out=dk[r])

        threaded_slices(backward, n, n * T * S)
        return (
            None if dq is None else dq.reshape(q.shape),
            None if dk is None else dk.reshape(k.shape),
            None if dvv is None else dvv.reshape(v.shape),
        )

    return out.reshape(*lead, T, dv), back


def upsample(x: Tensor, scale: int) -> Tensor:
    """Nearest-neighbour upsampling of the trailing spatial axes of ``(B, C, *spatial)``.

    Each value is repeated ``scale`` times along every spatial axis; the gradient sums
    each ``scale``-sized block back into one entry.

    Parameters
    ----------
    x : Tensor
        Input, of shape ``(batch, channels, *spatial)``.
    scale : int
        Number of times each entry is repeated along every spatial axis.

    Returns
    -------
    Tensor
        Output, with every spatial axis `scale` times longer.

    Raises
    ------
    ValueError
        ``x`` has no spatial axis, or ``scale < 1``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.upsample(nn.Tensor([[[1.0, 2.0]]]), 2).data
    array([[[1., 1., 2., 2.]]])
    """
    if type(scale) is not int or scale < 1:
        raise ValueError("scale must be an integer >= 1")
    if x.ndim < 3:
        raise ValueError(f"upsample needs shape (B, C, *spatial), not {x.shape}")
    out = x.data
    spatial = range(2, x.ndim)
    for axis in spatial:
        out = np.repeat(out, scale, axis=axis)

    def vjp(g: Array) -> tuple[Array]:
        shape: list[int] = list(x.shape[:2])
        for n in x.shape[2:]:
            shape += [n, scale]
        summed = tuple(3 + 2 * i for i in range(x.ndim - 2))
        return (g.reshape(shape).sum(axis=summed),)

    return Tensor.from_op(out, (x,), vjp)


def avg_pool(x: Tensor, size: int = 2) -> Tensor:
    """Mean over non-overlapping ``size``-sided blocks of the spatial axes of ``(B, C, *spatial)``.

    Parameters
    ----------
    x : Tensor
        Input, of shape ``(batch, channels, *spatial)``.
    size : int, default 2
        Side of the window, which is also the stride.

    Returns
    -------
    Tensor
        Window means, with every spatial axis `size` times shorter.

    Raises
    ------
    ValueError
        ``x`` has no spatial axis, ``size < 1``, or ``size`` does not divide every
        spatial length.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.avg_pool(nn.Tensor(np.arange(16.0).reshape(1, 1, 4, 4))).data
    array([[[[ 2.5,  4.5],
             [10.5, 12.5]]]])
    """
    if type(size) is not int or size < 1:
        raise ValueError("size must be an integer >= 1")
    if x.ndim < 3:
        raise ValueError(f"avg_pool needs shape (B, C, *spatial), not {x.shape}")
    if any(n % size for n in x.shape[2:]):
        raise ValueError(f"size {size} must divide the spatial axes of {x.shape}")
    shape: list[int] = list(x.shape[:2])
    for n in x.shape[2:]:
        shape += [n // size, size]
    return x.reshape(*shape).mean(axis=tuple(3 + 2 * i for i in range(x.ndim - 2)))
