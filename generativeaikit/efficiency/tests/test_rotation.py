"""Tests for SmoothQuant's scales, random rotations and the quantized product."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import efficiency as ef


def test_smooth_scales_ends_and_middle() -> None:
    rng = np.random.default_rng(0)
    a, W = np.array([1.0, 50.0, 0.1, 2.0]), rng.normal(size=(4, 3))
    w = np.abs(W).max(axis=1)
    assert np.allclose(a / ef.smooth_scales(a, W, 1.0), 1.0)
    assert np.allclose(w * ef.smooth_scales(a, W, 0.0), 1.0)
    s = ef.smooth_scales(a, W)
    assert np.allclose(a / s, w * s)
    assert ef.smooth_scales(np.array([0.0, 1, 1, 1]), W)[0] == 1.0
    with pytest.raises(ValueError):
        ef.smooth_scales(a, W, 1.5)
    with pytest.raises(ValueError):
        ef.smooth_scales(a[:2], W)


@pytest.mark.parametrize("n", [1, 5, 16])
def test_random_rotation_is_orthogonal(n: int) -> None:
    U = ef.random_rotation(n, seed=3)
    assert np.allclose(U.T @ U, np.eye(n))
    assert np.array_equal(U, ef.random_rotation(n, seed=3))


def test_hadamard_flattens_a_spike() -> None:
    spike = np.zeros(64)
    spike[5] = 3.0
    assert np.isclose(ef.incoherence(spike), 8.0)
    assert np.isclose(ef.incoherence(spike @ ef.hadamard(64)), 1.0)
    with pytest.raises(ValueError):
        ef.hadamard(6)
    with pytest.raises(ValueError):
        ef.incoherence(np.zeros(3))


def test_quantized_matmul_helps_with_outliers() -> None:
    rng = np.random.default_rng(0)
    x, W = rng.normal(size=(64, 16)), rng.normal(size=(16, 8))
    x[:, 3] *= 100
    W[3] /= 100
    exact = x @ W

    def error(**kw: object) -> float:
        return float(np.abs(ef.quantized_matmul(x, W, **kw) - exact).max())  # type: ignore[arg-type]

    s, U = ef.smooth_scales(np.abs(x).max(axis=0), W), ef.random_rotation(16)
    for per_token in (False, True):
        plain = error(per_token=per_token)
        assert error(scales=s, per_token=per_token) < 0.5 * plain
        assert error(rotation=U, per_token=per_token) < plain
    assert error(bits=16, scales=s) < 1e-2 * error(bits=8, scales=s)
    with pytest.raises(ValueError):
        ef.quantized_matmul(x, W[:4])
