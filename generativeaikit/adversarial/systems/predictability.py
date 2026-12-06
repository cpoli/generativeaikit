"""Predictability minimization (Schmidhuber 1992): an adversarial game inside a code.

An encoder maps ``x`` to code units ``c_i = sigmoid(.)``; for each unit a predictor
``P_i`` sees the other units and guesses ``c_i``. The predictors minimize
``E sum_i (P_i(c_{-i}) - c_i)^2``; the encoder (with a decoder that keeps the code
informative) *maximizes* the same error. At the equilibrium no unit is predictable from
the rest: the code is factorial, ``p(c) = prod_i p(c_i)``. Twenty-two years before
GANs, it is a minimax game between a representation and the models that try to predict
it,

.. math::

    \\min_{E, D} \\max_{P}\\; \\mathbb{E}\\,\\|D(c) - x\\|^2
    - \\lambda \\sum_i \\mathbb{E}\\,(P_i(c_{-i}) - c_i)^2, \\qquad c = E(x),

where the predictors ascend the negated term (Schmidhuber 1992, eq. 1-3; the decoder
term stands in for his variance and invertibility constraints).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.adversarial.core.base import PMResult
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["predictability_minimization"]

Array = npt.NDArray[np.float64]


def _predict(predictors: list[nn.MLP], c: nn.Tensor) -> nn.Tensor:
    m = c.shape[1]
    outs = [nn.sigmoid(P(c[:, [j for j in range(m) if j != i]])) for i, P in enumerate(predictors)]
    return nn.concat(outs, axis=1)


def predictability_minimization(
    x: npt.ArrayLike,
    code_dim: int = 2,
    steps: int = 1000,
    hidden: int = 8,
    lr: float = 1e-2,
    weight: float = 0.1,
    seed: int = DEFAULT_SEED,
) -> PMResult:
    """Train an encoder against per-unit predictors on the rows of ``x``.

    Parameters
    ----------
    x : array_like
        ``(n, d)`` inputs, used as one full batch.
    code_dim : int
        Number of sigmoid code units, at least 2.
    steps : int
        Alternating Adam steps: predictors first, then encoder and decoder.
    hidden : int
        Width of the one tanh hidden layer of every network.
    lr : float
        Adam learning rate of both sides.
    weight : float
        ``lambda``, the weight of the predictability term; 0 gives a plain autoencoder.
    seed : int
        Initialization seed.

    Returns
    -------
    PMResult

    Examples
    --------
    >>> from generativeaikit import adversarial as adv
    >>> pm = predictability_minimization(adv.factor_patterns(), steps=800, seed=3)
    >>> round(float(pm.prediction_error[-1]), 2)
    0.25
    """
    X = _validation.array(np.asarray(x, dtype=float), "x", ndim=2, finite=True)
    _validation.integer(code_dim, "code_dim", minimum=2)
    _validation.integer(steps, "steps", minimum=1)
    if weight < 0:
        raise ValueError("weight must be at least 0")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    enc = nn.MLP([d, hidden, code_dim], activation="tanh", rng=rng)
    dec = nn.MLP([code_dim, hidden, d], activation="tanh", rng=rng)
    predictors = [
        nn.MLP([code_dim - 1, hidden, 1], activation="tanh", rng=rng) for _ in range(code_dim)
    ]
    p_params = [p for P in predictors for p in P.parameters()]
    opt_p = nn.Adam(p_params, lr=lr)
    opt_e = nn.Adam(enc.parameters() + dec.parameters(), lr=lr)
    xt = nn.Tensor(X)
    pred_err, rec_err = np.zeros(steps), np.zeros(steps)
    for step in range(steps):
        target = nn.Tensor(nn.sigmoid(enc(xt)).data)
        p_loss = nn.mean((_predict(predictors, target) - target) ** 2)
        for p in p_params:
            p.grad = None
        p_loss.backward()
        opt_p.step()
        c = nn.sigmoid(enc(xt))
        rec = nn.mean((dec(c) - xt) ** 2)
        surprise = nn.mean((_predict(predictors, c) - c) ** 2)
        enc.zero_grad()
        dec.zero_grad()
        (rec - weight * surprise).backward()
        opt_e.step()
        pred_err[step], rec_err[step] = p_loss.item(), rec.item()
    with nn.no_grad():
        codes = nn.sigmoid(enc(xt)).data
    return PMResult(codes=codes, prediction_error=pred_err, reconstruction_error=rec_err)
