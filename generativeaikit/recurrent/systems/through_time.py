"""Backpropagation through time for a tanh RNN, written out by hand in NumPy.

Werbos (1990) unrolls the recurrence :math:`h_t = \\tanh(W_x[x_t] + h_{t-1} W_h + b)` into
a deep feed-forward network and runs the chain rule backwards through it:

.. math::

    \\delta_t = \\Big(\\frac{\\partial L_t}{\\partial h_t} + \\delta_{t+1} W_h^\\top\\Big)
    \\odot (1 - h_t^2).

*Truncated* BPTT (Williams and Peng, 1990) lets each loss reach back only ``truncate`` steps.

Real-time recurrent learning (Williams and Zipser, 1989) computes the same gradient forwards:
it carries the derivative of the state with respect to every weight, so it needs no stored
history and can update the weights at every step.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.recurrent.core.base import BPTTResult, RNNParams
from generativeaikit.recurrent.utils.checks import FloatArray

__all__ = ["bptt", "init_rnn", "rnn_forward", "rtrl", "train_bptt", "train_rtrl"]

IntArray = npt.NDArray[np.int64]


def init_rnn(vocab_size: int, hidden_size: int, seed: int = 0, scale: float = 1.0) -> RNNParams:
    """Random RNN weights: :math:`W_h` scaled to spectral radius ``scale``, the rest Gaussian.

    Parameters
    ----------
    vocab_size
        Number of token ids ``V``, for both input and output.
    hidden_size
        State width ``H``.
    seed
        Seed of the weights.
    scale
        Spectral radius of :math:`W_h`, positive; below 1 gradients tend to vanish.

    Returns
    -------
    RNNParams
        The weights, with zero biases.

    Examples
    --------
    >>> import numpy as np
    >>> p = init_rnn(5, 8, seed=0, scale=0.9)
    >>> bool(abs(np.max(np.abs(np.linalg.eigvals(p.W_h))) - 0.9) < 1e-10)
    True
    """
    _validation.integer(vocab_size, "vocab_size", 1)
    _validation.integer(hidden_size, "hidden_size", 1)
    _validation.seed(seed)
    _validation.positive(scale, "scale")
    rng = np.random.default_rng(seed)
    W_h = rng.normal(size=(hidden_size, hidden_size))
    W_h *= scale / np.max(np.abs(np.linalg.eigvals(W_h)))
    return RNNParams(
        W_x=rng.normal(0.0, 0.5, size=(vocab_size, hidden_size)),
        W_h=W_h,
        b=np.zeros(hidden_size),
        W_y=rng.normal(0.0, 1.0 / np.sqrt(hidden_size), size=(hidden_size, vocab_size)),
        c=np.zeros(vocab_size),
    )


def _ids(tokens: object, V: int, name: str) -> IntArray:
    arr = np.asarray(tokens)
    if arr.ndim != 1 or arr.dtype.kind not in "iu" or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D integer array")
    if arr.min() < 0 or arr.max() >= V:
        raise ValueError(f"{name} ids must lie in [0, {V})")
    return arr.astype(np.int64)


def rnn_forward(
    params: RNNParams, inputs: IntArray, h0: FloatArray | None = None
) -> tuple[FloatArray, FloatArray]:
    """Run a tanh RNN over a sequence of tokens.

    Parameters
    ----------
    params
        Weights of the network.
    inputs
        ``(T,)`` token ids.
    h0
        ``(H,)`` initial state; zeros when omitted.

    Returns
    -------
    tuple of numpy.ndarray
        ``(T, H)`` hidden states and ``(T, V)`` logits.

    Raises
    ------
    ValueError
        ``inputs`` is not a 1D array of valid ids.
    """
    x = _ids(inputs, params.W_x.shape[0], "inputs")
    h = np.zeros(params.W_h.shape[0]) if h0 is None else np.asarray(h0, dtype=np.float64)
    hs = np.empty((x.size, h.size))
    for t, xt in enumerate(x):
        h = np.tanh(params.W_x[xt] + h @ params.W_h + params.b)
        hs[t] = h
    return hs, hs @ params.W_y + params.c


def bptt(
    params: RNNParams,
    inputs: IntArray,
    targets: IntArray,
    h0: FloatArray | None = None,
    truncate: int | None = None,
) -> BPTTResult:
    """Mean cross-entropy of next-token ``targets`` and its gradient by (truncated) BPTT.

    Parameters
    ----------
    params
        Weights of the network.
    inputs
        ``(T,)`` token ids.
    targets
        ``(T,)`` id to predict at each step.
    h0
        ``(H,)`` initial state; zeros when omitted.
    truncate
        Let each step's loss flow back at most this many steps; ``None`` is full BPTT.

    Returns
    -------
    BPTTResult
        The loss in nats per token, its gradients and the ``(T, H)`` hidden states.

    Raises
    ------
    ValueError
        ``inputs`` and ``targets`` differ in length, or an invalid id or ``truncate``.

    Examples
    --------
    >>> import numpy as np
    >>> p = init_rnn(3, 4)
    >>> r = bptt(p, np.array([0, 1, 2]), np.array([1, 2, 0]))
    >>> r.grads.W_h.shape, r.hidden.shape
    ((4, 4), (3, 4))
    """
    x = _ids(inputs, params.W_x.shape[0], "inputs")
    y = _ids(targets, params.W_y.shape[1], "targets")
    if x.size != y.size:
        raise ValueError("inputs and targets must have the same length")
    if truncate is not None:
        _validation.integer(truncate, "truncate", 1)
    T, H = x.size, params.W_h.shape[0]
    hs, logits = rnn_forward(params, x, h0)
    prev = np.vstack([np.zeros(H) if h0 is None else np.asarray(h0, dtype=np.float64), hs[:-1]])
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    loss = float(-np.mean(np.log(p[np.arange(T), y])))
    dlogits = p.copy()
    dlogits[np.arange(T), y] -= 1.0
    dlogits /= T
    dW_x, dW_h, db = np.zeros_like(params.W_x), np.zeros_like(params.W_h), np.zeros_like(params.b)
    dh_out = dlogits @ params.W_y.T

    def accumulate(s: int, dh: FloatArray) -> FloatArray:
        dz = dh * (1.0 - hs[s] ** 2)
        dW_x[x[s]] += dz
        dW_h[...] += np.outer(prev[s], dz)
        db[...] += dz
        return np.asarray(dz @ params.W_h.T, dtype=np.float64)

    if truncate is None:
        carry = np.zeros(H)
        for s in range(T - 1, -1, -1):
            carry = accumulate(s, dh_out[s] + carry)
    else:
        for t in range(T):
            dh = dh_out[t]
            for s in range(t, max(-1, t - truncate), -1):
                dh = accumulate(s, dh)
    grads = RNNParams(W_x=dW_x, W_h=dW_h, b=db, W_y=hs.T @ dlogits, c=dlogits.sum(axis=0))
    return BPTTResult(loss=loss, grads=grads, hidden=hs)


def train_bptt(
    params: RNNParams,
    ids: IntArray,
    steps: int,
    seq_len: int = 16,
    lr: float = 0.1,
    truncate: int | None = None,
    clip: float = 5.0,
    seed: int = 0,
) -> tuple[RNNParams, FloatArray]:
    """Train on random ``seq_len`` windows of ``ids`` by SGD with gradient-norm clipping.

    Parameters
    ----------
    params
        Starting weights, left unchanged.
    ids
        Token ids of the training text, more than ``seq_len`` of them.
    steps
        Number of updates, one window each.
    seq_len
        Tokens per window; every window starts from a zero state.
    lr
        Learning rate.
    truncate
        Steps each loss flows back, as in :func:`bptt`; ``None`` is full BPTT.
    clip
        Largest allowed norm of the whole gradient; a longer one is scaled down to it.
    seed
        Seed of the window positions.

    Returns
    -------
    tuple
        The trained parameters and the ``(steps,)`` loss curve.

    Examples
    --------
    >>> import numpy as np
    >>> ids = np.tile(np.arange(4), 20)
    >>> _, losses = train_bptt(init_rnn(4, 8), ids, steps=200, seq_len=8, lr=0.5)
    >>> bool(losses[-10:].mean() < 0.1 * losses[:10].mean())
    True
    """
    seq = _ids(ids, params.W_x.shape[0], "ids")
    _validation.integer(steps, "steps", 1)
    _validation.integer(seq_len, "seq_len", 1)
    _validation.positive(lr, "lr")
    _validation.positive(clip, "clip")
    _validation.seed(seed)
    if seq.size <= seq_len:
        raise ValueError("ids must be longer than seq_len")
    rng = np.random.default_rng(seed)
    fields = ("W_x", "W_h", "b", "W_y", "c")
    current = {f: getattr(params, f).copy() for f in fields}
    losses = np.empty(steps)
    for i in range(steps):
        s = int(rng.integers(0, seq.size - seq_len))
        r = bptt(
            RNNParams(**current),
            seq[s : s + seq_len],
            seq[s + 1 : s + seq_len + 1],
            truncate=truncate,
        )
        g = {f: getattr(r.grads, f) for f in fields}
        norm = np.sqrt(sum(float((v * v).sum()) for v in g.values()))
        factor = min(1.0, clip / (norm + 1e-12))
        for f in fields:
            current[f] -= lr * factor * g[f]
        losses[i] = r.loss
    return RNNParams(**current), losses


_Sensitivity = tuple[FloatArray, FloatArray, FloatArray]


def _rtrl_start(params: RNNParams) -> _Sensitivity:
    """Zero derivatives of the state by ``W_x``, ``W_h`` and ``b``; the state is the last axis."""
    V, H = params.W_x.shape
    return np.zeros((V, H, H)), np.zeros((H, H, H)), np.zeros((H, H))


def _rtrl_step(
    params: RNNParams, token: int, h: FloatArray, sens: _Sensitivity
) -> tuple[FloatArray, _Sensitivity]:
    """Advance the state and its derivatives by one token."""
    dx, dh, db = (s @ params.W_h for s in sens)
    unit = np.arange(h.size)
    dx[token, unit, unit] += 1.0
    dh[:, unit, unit] += h[:, None]
    db[unit, unit] += 1.0
    new = np.tanh(params.W_x[token] + h @ params.W_h + params.b)
    slope = 1.0 - new**2
    return new, (dx * slope, dh * slope, db * slope)


def _output_error(params: RNNParams, h: FloatArray, target: int) -> tuple[float, FloatArray]:
    """Cross-entropy of one prediction and its gradient by the logits."""
    logits = h @ params.W_y + params.c
    p = np.exp(logits - np.max(logits))
    p /= p.sum()
    loss = -float(np.log(p[target]))
    p[target] -= 1.0
    return loss, p


def rtrl(
    params: RNNParams, inputs: IntArray, targets: IntArray, h0: FloatArray | None = None
) -> BPTTResult:
    """The loss and gradient of :func:`bptt`, computed forwards in time.

    Real-time recurrent learning carries the sensitivity
    :math:`S_t = \\partial h_t / \\partial \\theta` along with the state,

    .. math::

        S_t = \\Big(S_{t-1} W_h + \\frac{\\partial^+ z_t}{\\partial \\theta}\\Big)
        \\odot (1 - h_t^2), \\qquad z_t = W_x[x_t] + h_{t-1} W_h + b,

    where :math:`\\partial^+` holds :math:`h_{t-1}` fixed. Storage does not grow with the
    sequence, but :math:`S` has :math:`H^3` entries for :math:`W_h` and each step costs
    :math:`O(H^4)`.

    Parameters
    ----------
    params
        Weights of the network.
    inputs
        ``(T,)`` token ids.
    targets
        ``(T,)`` id to predict at each step.
    h0
        ``(H,)`` initial state; zeros when omitted.

    Returns
    -------
    BPTTResult
        The loss in nats per token, its gradients and the ``(T, H)`` hidden states.

    Raises
    ------
    ValueError
        ``inputs`` and ``targets`` differ in length, or contain an invalid id.

    References
    ----------
    R. J. Williams and D. Zipser, "A learning algorithm for continually running fully
    recurrent neural networks", *Neural Computation* 1(2), 270-280 (1989).

    Examples
    --------
    >>> import numpy as np
    >>> p, x, y = init_rnn(3, 4), np.array([0, 1, 2]), np.array([1, 2, 0])
    >>> bool(np.allclose(rtrl(p, x, y).grads.W_h, bptt(p, x, y).grads.W_h, rtol=1e-6))
    True
    """
    x = _ids(inputs, params.W_x.shape[0], "inputs")
    y = _ids(targets, params.W_y.shape[1], "targets")
    if x.size != y.size:
        raise ValueError("inputs and targets must have the same length")
    h = np.zeros(params.W_h.shape[0]) if h0 is None else np.asarray(h0, dtype=np.float64)
    sens = _rtrl_start(params)
    total = 0.0
    grads = {f: np.zeros_like(getattr(params, f)) for f in ("W_x", "W_h", "b", "W_y", "c")}
    hidden = np.empty((x.size, h.size))
    for t in range(x.size):
        h, sens = _rtrl_step(params, int(x[t]), h, sens)
        loss, error = _output_error(params, h, int(y[t]))
        total += loss
        for name, g in _rtrl_gradient(params, h, sens, error).items():
            grads[name] += g / x.size
        hidden[t] = h
    return BPTTResult(loss=total / x.size, grads=RNNParams(**grads), hidden=hidden)


def _rtrl_gradient(
    params: RNNParams, h: FloatArray, sens: _Sensitivity, error: FloatArray
) -> dict[str, FloatArray]:
    """Gradient of one step's loss by every weight."""
    dh = params.W_y @ error
    return {
        "W_x": sens[0] @ dh,
        "W_h": sens[1] @ dh,
        "b": sens[2] @ dh,
        "W_y": np.outer(h, error),
        "c": error,
    }


def train_rtrl(
    params: RNNParams, ids: IntArray, lr: float = 0.1, clip: float = 1.0
) -> tuple[RNNParams, FloatArray]:
    """Learn online from one pass over a stream, updating the weights after every token.

    The state and its sensitivities are never reset, so there is no window and no truncation.
    Because the weights change while the sensitivities accumulate, the gradient is exact only
    in the limit of a small learning rate.

    Parameters
    ----------
    params
        Starting weights, left unchanged.
    ids
        Token ids of the stream, at least 2 of them; each one is predicted from those before.
    lr
        Learning rate.
    clip
        Largest allowed norm of the whole gradient at one step; a longer one is scaled down.

    Returns
    -------
    tuple
        The trained parameters and the ``(len(ids) - 1,)`` loss at each step, measured before
        that step's update.

    Raises
    ------
    ValueError
        Fewer than two ids, or an invalid id, ``lr`` or ``clip``.

    Examples
    --------
    >>> import numpy as np
    >>> _, losses = train_rtrl(init_rnn(4, 8), np.tile(np.arange(4), 100))
    >>> bool(losses[-20:].mean() < 0.2 * losses[:20].mean())
    True
    """
    seq = _ids(ids, params.W_x.shape[0], "ids")
    _validation.positive(lr, "lr")
    _validation.positive(clip, "clip")
    if seq.size < 2:
        raise ValueError("ids must hold at least two tokens")
    current = {f: getattr(params, f).copy() for f in ("W_x", "W_h", "b", "W_y", "c")}
    live = RNNParams(**current)  # shares the arrays updated in place below
    h, sens = np.zeros(params.W_h.shape[0]), _rtrl_start(params)
    losses = np.empty(seq.size - 1)
    for t in range(seq.size - 1):
        h, sens = _rtrl_step(live, int(seq[t]), h, sens)
        losses[t], error = _output_error(live, h, int(seq[t + 1]))
        grads = _rtrl_gradient(live, h, sens, error)
        norm = np.sqrt(sum(float((g * g).sum()) for g in grads.values()))
        factor = min(1.0, clip / (norm + 1e-12))
        for name, g in grads.items():
            current[name] -= lr * factor * g
    return live, losses
