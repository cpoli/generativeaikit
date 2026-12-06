"""Vanishing and exploding gradients: how much a late state depends on an early one.

For :math:`h_t = \\tanh(\\dots + h_{t-1} W_h)` the Jacobian is
:math:`J_t = \\partial h_t / \\partial h_{t-1} = \\mathrm{diag}(1 - h_t^2)\\, W_h^\\top`, and

.. math::

    \\Big\\lVert \\frac{\\partial h_T}{\\partial h_t} \\Big\\rVert
    = \\Big\\lVert \\prod_{s=t+1}^{T} J_s \\Big\\rVert
    \\le \\big(\\lVert W_h \\rVert \\max_s \\lVert \\mathrm{diag}(1 - h_s^2) \\rVert\\big)^{T-t},

which shrinks geometrically when the bound is below 1 (Bengio, Simard and Frasconi, 1994;
Hochreiter, 1991). The LSTM's additive cell path avoids the product.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.recurrent.core.base import GradientFlow, RNNParams
from generativeaikit.recurrent.systems.rnn import RecurrentNet
from generativeaikit.recurrent.systems.through_time import rnn_forward
from generativeaikit.recurrent.utils.checks import FloatArray, float_array

__all__ = ["jacobian_norms", "rnn_jacobian_flow", "state_gradient_flow"]


def jacobian_norms(W_h: FloatArray, hidden: FloatArray) -> GradientFlow:
    """Spectral norms of :math:`\\partial h_{T-1} / \\partial h_{T-1-\\ell}` for lags ``1..T-1``.

    Parameters
    ----------
    W_h
        ``(H, H)`` recurrent weights.
    hidden
        ``(T, H)`` tanh hidden states.

    Raises
    ------
    ValueError
        Shapes disagree or fewer than two steps.

    Examples
    --------
    >>> import numpy as np
    >>> g = jacobian_norms(0.5 * np.eye(2), np.zeros((4, 2)))
    >>> g.norms.tolist()
    [0.5, 0.25, 0.125]
    """
    W = float_array(W_h, "W_h", 2)
    hs = float_array(hidden, "hidden", 2)
    if W.shape != (hs.shape[1], hs.shape[1]) or hs.shape[0] < 2:
        raise ValueError("W_h must be (H, H) and hidden (T, H) with T >= 2")
    T = hs.shape[0]
    P = np.eye(W.shape[0])
    norms = np.empty(T - 1)
    for lag in range(1, T):
        s = T - lag  # multiply on the right by J_s
        P = P @ ((1.0 - hs[s] ** 2)[:, None] * W.T)
        norms[lag - 1] = np.linalg.norm(P, 2)
    return GradientFlow(lags=np.arange(1, T, dtype=np.int64), norms=norms)


def rnn_jacobian_flow(params: RNNParams, inputs: npt.NDArray[np.int64]) -> GradientFlow:
    """:func:`jacobian_norms` along the trajectory of
    :func:`~generativeaikit.recurrent.rnn_forward`.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.recurrent import init_rnn
    >>> g = rnn_jacobian_flow(init_rnn(3, 8, scale=0.5), np.zeros(10, dtype=np.int64))
    >>> bool(g.norms[-1] < g.norms[0])
    True
    """
    hs, _ = rnn_forward(params, inputs)
    return jacobian_norms(params.W_h, hs)


def state_gradient_flow(
    model: RecurrentNet, tokens: npt.NDArray[np.int64], targets: npt.NDArray[np.int64]
) -> GradientFlow:
    """Norms of :math:`\\partial L / \\partial h_t` for the last-step loss, from engine autodiff.

    ``L`` is the cross-entropy of the final output against ``targets`` (shape ``(B,)``);
    each state's gradient is kept with :meth:`~generativeaikit.neural.Tensor.retain_grad`, and its
    Frobenius norm is reported against the lag ``T - 1 - t``.

    Examples
    --------
    >>> import numpy as np
    >>> m = RecurrentNet(3, 4, "elman", n_out=2)
    >>> g = state_gradient_flow(m, np.zeros((2, 5), dtype=np.int64), np.array([0, 1]))
    >>> g.lags.tolist()
    [0, 1, 2, 3, 4]
    """
    for p in model.parameters():
        p.grad = None
    logits = model(tokens, retain=True)
    T = logits.shape[1]
    nn.cross_entropy(logits[:, T - 1], np.asarray(targets, dtype=np.int64)).backward()
    norms = np.array(
        [0.0 if h.grad is None else float(np.linalg.norm(h.grad)) for h in reversed(model.states)]
    )
    return GradientFlow(lags=np.arange(T, dtype=np.int64), norms=norms)
