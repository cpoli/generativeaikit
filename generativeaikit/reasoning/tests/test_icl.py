"""In-context regression: least squares, one GD step and the transformer (Garg; von Oswald)."""

import numpy as np
import pytest

from generativeaikit import neural
from generativeaikit.reasoning.systems import icl


def test_regression_prompts_and_noise_check():
    p = icl.regression_prompts(3, 6, 2, noise=0.0, seed=0)
    assert np.allclose(p.y, np.einsum("nkd,nd->nk", p.x, p.w))
    with pytest.raises(ValueError, match="non-negative"):
        icl.regression_prompts(1, 2, 2, noise=-0.1)


def test_least_squares_is_exact_once_points_reach_dim():
    p = icl.regression_prompts(20, 8, 3, seed=1)
    pred = icl.least_squares_predictions(p.x, p.y)
    assert np.allclose(pred[:, 3:], p.y[:, 3:])
    assert not np.allclose(pred[:, 1:3], p.y[:, 1:3])


def test_one_gd_step_error_matches_the_closed_form():
    # E||eta X^T X w - w||^2 = dim (dim + 1) / (k + dim + 1) at eta = 1 / (k + dim + 1).
    dim = 3
    p = icl.regression_prompts(40000, 6, dim, seed=2)
    err = ((icl.gd_predictions(p.x, p.y) - p.y) ** 2).mean(axis=0)
    k = np.arange(1, 6)
    assert np.allclose(err[1:], dim * (dim + 1) / (k + dim + 1), rtol=0.05)
    # The optimal rate beats a rate twice as large.
    worse = ((icl.gd_predictions(p.x, p.y, eta=2 * icl.optimal_gd_rate(4, dim)) - p.y) ** 2).mean(0)
    assert worse[4] > err[4]


def test_linear_attention_with_gd_weights_is_one_gd_step():
    p = icl.regression_prompts(5, 7, 3, seed=3)
    eta = 0.1
    WQ, WK, WV = icl.gd_attention_weights(3, eta)
    tokens = np.concatenate([p.x[:, :6], p.y[:, :6, None]], axis=-1)
    query = np.concatenate([p.x[:, 6], np.zeros((5, 1))], axis=-1)
    out = icl.linear_attention(tokens, query, WQ, WK, WV)[:, 0]
    assert np.allclose(out, icl.gd_predictions(p.x, p.y, eta=eta)[:, 6])


def test_transformer_predictions_are_causal():
    model = icl.ICLTransformer(dim=2, points=5, d_model=16, n_layers=1, n_heads=2, seed=0)
    p = icl.regression_prompts(2, 5, 2, seed=0)
    y2 = p.y.copy()
    y2[:, 3] += 10.0
    with neural.no_grad():
        a, b = model(p.x, p.y).data, model(p.x, y2).data
    # The prediction of y_i reads only the points before it.
    assert np.allclose(a[:, :4], b[:, :4]) and not np.allclose(a[:, 4], b[:, 4])


def test_training_and_comparison():
    model = icl.ICLTransformer(dim=2, points=4, d_model=16, n_layers=1, n_heads=2, seed=0)
    out = icl.train_icl(model, steps=30, batch=32, lr=3e-3, seed=0)
    assert out.losses[-5:].mean() < out.losses[:5].mean()
    cmp = icl.compare_icl(model, n=256, seed=1)
    assert cmp.shots.tolist() == [0, 1, 2, 3]
    assert cmp.least_squares[2:].max() < 1e-12
    # With no points every predictor says 0, error about 1 after dividing by dim.
    assert abs(cmp.least_squares[0] - cmp.gd_step[0]) < 1e-12
