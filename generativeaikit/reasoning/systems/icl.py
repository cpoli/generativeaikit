"""In-context learning as regression (Garg et al. 2022; von Oswald et al. 2023).

A prompt lists points ``(x_1, y_1), ..., (x_K, y_K)`` of a random linear function
``y = w . x`` with ``w ~ N(0, I)``. A transformer trained on many such prompts predicts
each ``y_i`` from the points before it, without any weight update: the few-shot curve of
GPT-3 (Brown et al. 2020) in a setting where the Bayes-optimal learner is known.
Its errors are compared with least squares and with one step of gradient descent, which a
single linear self-attention layer implements exactly (:func:`gd_attention_weights`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation, neural
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.reasoning.core.base import ICLComparison
from generativeaikit.reasoning.systems.backbone import Backbone

__all__ = [
    "ICLTransformer",
    "RegressionPrompts",
    "compare_icl",
    "gd_attention_weights",
    "gd_predictions",
    "least_squares_predictions",
    "linear_attention",
    "optimal_gd_rate",
    "regression_prompts",
    "train_icl",
]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = np.ndarray


@dataclass(frozen=True)
class RegressionPrompts:
    """Prompts of noisy linear functions.

    Attributes
    ----------
    x
        ``(n, K, dim)`` inputs, standard normal.
    y
        ``(n, K)`` targets ``x . w + noise``.
    w
        ``(n, dim)`` the hidden weight vector of each prompt.
    """

    x: FloatArray
    y: FloatArray
    w: FloatArray


def regression_prompts(
    n: int, points: int, dim: int, noise: float = 0.0, seed: int = DEFAULT_SEED
) -> RegressionPrompts:
    """Sample ``n`` prompts of ``points`` points from random linear functions.

    Parameters
    ----------
    n
        Number of prompts, each with its own weight vector.
    points
        Points per prompt, ``K``.
    dim
        Input dimension.
    noise
        Standard deviation of the Gaussian noise added to ``y``.
    seed
        Seed of the weights, inputs and noise.

    Returns
    -------
    RegressionPrompts
        The inputs, targets and hidden weights.

    Raises
    ------
    ValueError
        ``noise`` is negative.

    Examples
    --------
    >>> p = regression_prompts(2, 5, 3, seed=0)
    >>> p.x.shape, bool(np.allclose(p.y, np.einsum("nkd,nd->nk", p.x, p.w)))
    ((2, 5, 3), True)
    """
    _validation.integer(n, "n", 1)
    _validation.integer(points, "points", 1)
    _validation.integer(dim, "dim", 1)
    if noise < 0:
        raise ValueError("noise must be non-negative")
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, dim))
    x = rng.normal(size=(n, points, dim))
    y = np.einsum("nkd,nd->nk", x, w) + noise * rng.normal(size=(n, points))
    return RegressionPrompts(x, y, w)


def least_squares_predictions(x: FloatArray, y: FloatArray) -> FloatArray:
    """Predict each ``y_i`` by minimum-norm least squares on the points before it.

    With no points the prediction is 0; below ``dim`` points it is the
    minimum-norm interpolant, the posterior mean under ``w ~ N(0, I)`` without noise.

    Parameters
    ----------
    x
        ``(n, K, dim)`` inputs.
    y
        ``(n, K)`` targets.

    Returns
    -------
    numpy.ndarray
        ``(n, K)`` predictions; column ``i`` uses points ``0`` to ``i - 1``.

    Examples
    --------
    >>> p = regression_prompts(1, 6, 2, seed=0)
    >>> pred = least_squares_predictions(p.x, p.y)
    >>> float(pred[0, 0]), bool(np.allclose(pred[0, 2:], p.y[0, 2:]))
    (0.0, True)
    """
    n, K, _ = x.shape
    out = np.zeros((n, K))
    for i in range(1, K):
        w = np.einsum("nij,nj->ni", np.linalg.pinv(x[:, :i]), y[:, :i])
        out[:, i] = np.einsum("nd,nd->n", w, x[:, i])
    return out


def optimal_gd_rate(points: int, dim: int) -> float:
    """The step size ``1 / (k + dim + 1)`` that minimises one-step GD's expected error.

    From ``w_hat = eta X^T X w`` with ``E[(X^T X)^2] = k (k + dim + 1) I`` for standard
    normal ``X`` with ``k`` rows; the expected squared error is then
    ``dim (dim + 1) / (k + dim + 1)``.

    Parameters
    ----------
    points
        Number of points ``k`` in the gradient, 0 or more.
    dim
        Input dimension.

    Returns
    -------
    float
        The step size for the summed (not averaged) squared loss.

    Examples
    --------
    >>> optimal_gd_rate(4, 3)
    0.125
    """
    _validation.integer(points, "points", 0)
    _validation.integer(dim, "dim", 1)
    return 1.0 / (points + dim + 1)


def gd_predictions(x: FloatArray, y: FloatArray, eta: float | None = None) -> FloatArray:
    """Predict each ``y_i`` after one gradient step from ``w = 0`` on the earlier points.

    The squared loss ``1/2 sum_j (w . x_j - y_j)^2`` has gradient ``-sum_j y_j x_j`` at
    zero, so ``w_1 = eta sum_{j<i} y_j x_j``. ``eta=None`` uses :func:`optimal_gd_rate`
    for each prefix length.

    Parameters
    ----------
    x
        ``(n, K, dim)`` inputs.
    y
        ``(n, K)`` targets.
    eta
        Step size shared by all prefixes, or ``None`` for the optimal one of each.

    Returns
    -------
    numpy.ndarray
        ``(n, K)`` predictions; column ``i`` uses points ``0`` to ``i - 1``.

    Examples
    --------
    >>> x = np.array([[[1.0, 0.0], [2.0, 1.0]]]); y = np.array([[3.0, 0.0]])
    >>> gd_predictions(x, y, eta=0.5).tolist()
    [[0.0, 3.0]]
    """
    n, K, dim = x.shape
    out = np.zeros((n, K))
    for i in range(1, K):
        rate = optimal_gd_rate(i, dim) if eta is None else eta
        w = rate * np.einsum("nj,njd->nd", y[:, :i], x[:, :i])
        out[:, i] = np.einsum("nd,nd->n", w, x[:, i])
    return out


def gd_attention_weights(dim: int, eta: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Query, key and value matrices of the linear attention layer that does one GD step.

    Tokens are ``e_j = (x_j, y_j)`` and the query is ``(x_q, 0)``. With
    ``W_K = W_Q = [I 0]`` and ``W_V`` reading ``eta * y``, the layer's output
    ``sum_j (W_V e_j) (W_K e_j) . (W_Q e_q)`` equals ``eta sum_j y_j x_j . x_q``, the
    one-step GD prediction (von Oswald et al. 2023, Proposition 1).

    Parameters
    ----------
    dim
        Input dimension of the regression problem.
    eta
        Step size of the gradient step.

    Returns
    -------
    tuple of numpy.ndarray
        ``W_Q`` and ``W_K`` of shape ``(dim, dim + 1)`` and ``W_V`` of shape ``(1, dim + 1)``.
    """
    _validation.integer(dim, "dim", 1)
    WQ = np.hstack([np.eye(dim), np.zeros((dim, 1))])
    WV = np.zeros((1, dim + 1))
    WV[0, dim] = eta
    return WQ, WQ.copy(), WV


def linear_attention(
    tokens: FloatArray, query: FloatArray, WQ: FloatArray, WK: FloatArray, WV: FloatArray
) -> FloatArray:
    """Unnormalised linear self-attention ``sum_j (W_V e_j) (W_K e_j . W_Q q)``.

    Parameters
    ----------
    tokens
        ``(n, k, d)`` context tokens.
    query
        ``(n, d)`` query tokens.
    WQ, WK, WV
        Projection matrices with ``d`` columns.

    Returns
    -------
    numpy.ndarray
        ``(n, rows of W_V)`` outputs.

    Examples
    --------
    >>> WQ, WK, WV = gd_attention_weights(2, eta=0.5)
    >>> tokens = np.array([[[1.0, 0.0, 3.0]]]); query = np.array([[2.0, 1.0, 0.0]])
    >>> linear_attention(tokens, query, WQ, WK, WV).tolist()
    [[3.0]]
    """
    scores = np.einsum("nkd,ed,nf,ef->nk", tokens, WK, query, WQ)
    out: FloatArray = np.einsum("nk,nkd,vd->nv", scores, tokens, WV)
    return out


class ICLTransformer(neural.Module):
    """A causal transformer that reads interleaved ``x`` and ``y`` tokens (Garg et al. 2022).

    Token ``2i`` is ``(x_i, 0)`` and token ``2i + 1`` is ``(0, y_i)``; the prediction of
    ``y_i`` is read from the hidden state at token ``2i``, which has seen only the earlier
    points.

    Parameters
    ----------
    dim
        Input dimension of the regression problems.
    points
        Most points per prompt.
    d_model, n_layers, n_heads
        Transformer shape.
    seed
        Seed of the initial weights.

    Examples
    --------
    >>> model = ICLTransformer(dim=2, points=4, d_model=16, n_layers=1, n_heads=2, seed=0)
    >>> p = regression_prompts(3, 4, 2, seed=0)
    >>> model(p.x, p.y).shape
    (3, 4)
    """

    def __init__(
        self,
        dim: int,
        points: int,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 4,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(dim, "dim", 1)
        _validation.integer(points, "points", 1)
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.points = points
        self.read_in = neural.Linear(dim + 1, d_model, rng=rng)
        self.backbone = Backbone(d_model, n_layers, n_heads, 2 * points, seed=seed + 1)
        self.read_out = neural.Linear(d_model, 1, rng=rng)

    def forward(self, x: FloatArray, y: FloatArray) -> neural.Tensor:
        """Predictions ``(n, K)`` of each ``y_i`` from the points before it.

        Parameters
        ----------
        x
            ``(n, K, dim)`` inputs, with ``K`` at most ``points``.
        y
            ``(n, K)`` targets. The last column is never used by a prediction.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(n, K)`` predictions; the first column has seen no target.
        """
        n, K, dim = x.shape
        seq = np.zeros((n, 2 * K, dim + 1))
        seq[:, 0::2, :dim] = x
        seq[:, 1::2, dim] = y
        h = self.backbone(self.read_in(neural.Tensor(seq)))
        out: neural.Tensor = self.read_out(h[:, 0::2]).reshape(n, K)
        return out


def train_icl(
    model: ICLTransformer,
    steps: int,
    batch: int = 64,
    lr: float = 1e-3,
    noise: float = 0.0,
    seed: int = DEFAULT_SEED,
) -> neural.TrainResult:
    """Train on fresh random-function prompts each step (mean squared error, all positions).

    Parameters
    ----------
    model
        The model, updated in place; it sets the dimension and the points per prompt.
    steps
        Number of AdamW updates.
    batch
        Prompts per step.
    lr
        Peak learning rate of the warmup and cosine schedule.
    noise
        Standard deviation of the noise on the targets.
    seed
        Seed of the prompts; step ``t`` uses ``seed + t``.

    Returns
    -------
    generativeaikit.neural.TrainResult
        The loss curve.

    Examples
    --------
    >>> model = ICLTransformer(dim=2, points=4, d_model=16, n_layers=1, n_heads=2, seed=0)
    >>> out = train_icl(model, steps=20, batch=16, seed=0)
    >>> bool(out.losses[-5:].mean() < out.losses[:5].mean())
    True
    """
    counter = iter(range(10**9))

    def draw(rng: np.random.Generator) -> RegressionPrompts:
        return regression_prompts(batch, model.points, model.dim, noise, seed=seed + next(counter))

    def loss(m: neural.Module, p: RegressionPrompts) -> neural.Tensor:
        error: neural.Tensor = ((m(p.x, p.y) - p.y) ** 2).mean()
        return error

    opt = neural.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    return neural.train(
        model,
        draw,
        loss,
        opt,
        steps,
        seed=seed,
        log_every=min(50, steps),
        schedule=lambda t: neural.cosine(t, lr, steps, warmup=min(100, steps // 10)),
        clip=1.0,
    )


def compare_icl(
    model: ICLTransformer, n: int = 512, noise: float = 0.0, seed: int = DEFAULT_SEED
) -> ICLComparison:
    """Mean squared error per number of in-context points, for the model and baselines.

    Errors are divided by ``dim``, so predicting 0 scores about 1 (Garg et al. 2022).

    Parameters
    ----------
    model
        A trained model.
    n
        Number of test prompts.
    noise
        Standard deviation of the noise on the targets.
    seed
        Seed of the test prompts.

    Returns
    -------
    ICLComparison
        Errors of the transformer, least squares and optimally tuned one-step GD.
    """
    p = regression_prompts(n, model.points, model.dim, noise, seed=seed)
    with neural.no_grad():
        pred = model(p.x, p.y).data

    def mse(q: FloatArray) -> FloatArray:
        return np.asarray(((q - p.y) ** 2).mean(axis=0) / model.dim)

    return ICLComparison(
        shots=np.arange(model.points),
        transformer=mse(pred),
        least_squares=mse(least_squares_predictions(p.x, p.y)),
        gd_step=mse(gd_predictions(p.x, p.y)),
    )
