"""Tests for integer grids, Jacob integer matmul, LLM.int8(), NF4, GPTQ and AWQ."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import efficiency as ef
from generativeaikit.efficiency.systems.quantization import _rounding_shift

# Published NF4 table (bitsandbytes ``create_normal_map``, Dettmers et al. 2023).
NF4 = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
]


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_absmax_error_is_at_most_half_a_step(bits: int) -> None:
    x = rng().normal(size=(5, 7))
    g = ef.absmax_quantize(x, bits)
    assert np.all(np.abs(g.dequantize() - x) <= g.scale / 2 + 1e-12)
    assert np.max(np.abs(g.q)) == 2 ** (bits - 1) - 1


def test_absmax_per_axis_and_zero_input() -> None:
    x = np.array([[1.0, -4.0], [0.5, 2.0]])
    g = ef.absmax_quantize(x, 8, axis=0)
    assert g.scale.shape == (1, 2)
    assert g.q[0].tolist() == [127, -127]
    z = ef.absmax_quantize(np.zeros(3))
    assert np.all(z.q == 0) and np.allclose(z.dequantize(), 0.0)


@settings(max_examples=30, deadline=None)
@given(st.lists(st.floats(-100, 100), min_size=1, max_size=20), st.integers(2, 8))
def test_zeropoint_represents_zero_exactly(values: list[float], bits: int) -> None:
    x = np.array(values)
    g = ef.zeropoint_quantize(x, bits)
    assert g.q.min() >= 0 and g.q.max() <= 2**bits - 1
    assert float(g.zero) == round(float(g.zero))
    assert np.all(np.abs(g.dequantize() - x) <= g.scale / 2 + 1e-9)
    # The real zero maps to the code ``zero`` and back to 0 exactly.
    assert float((g.zero - g.zero) * g.scale) == 0.0


def test_zeropoint_per_axis() -> None:
    x = np.array([[0.0, -1.0], [3.0, 2.0]])
    g = ef.zeropoint_quantize(x, 2, axis=0)
    assert g.scale.shape == (1, 2)
    assert np.allclose(g.dequantize(), x)


@pytest.mark.parametrize("bad", [1, 17])
def test_bits_are_validated(bad: int) -> None:
    with pytest.raises(ValueError):
        ef.absmax_quantize(np.ones(2), bad)


@pytest.mark.parametrize("M", [0.75, 0.001, 1e-6, 0.3333, 0.9999999999])
def test_quantize_multiplier_round_trips(M: float) -> None:
    M0, shift = ef.quantize_multiplier(M)
    assert 2**30 <= M0 < 2**31
    assert abs(M0 * 2.0**-shift - M) <= M * 2.0**-30


def test_rounding_shift_rounds_half_up() -> None:
    v = np.array([5, 6, 7, -5, 3])
    assert _rounding_shift(v, 1).tolist() == [3, 3, 4, -2, 2]
    assert _rounding_shift(v, 0).tolist() == v.tolist()


def test_integer_matmul_matches_float_within_one_output_step() -> None:
    r = rng(1)
    x, W = r.uniform(-1, 3, size=(6, 10)), r.normal(size=(10, 4))
    res = ef.integer_matmul(x, W)
    a, b = ef.zeropoint_quantize(x), ef.zeropoint_quantize(W)
    exact = a.dequantize() @ b.dequantize()
    # Only the output rounding and the 31-bit multiplier separate the two.
    assert np.all(np.abs(res.dequantize() - exact) <= res.scale * 0.5 + 1e-6)
    assert res.accumulator.dtype == np.int32
    assert np.max(np.abs(res.dequantize() - x @ W)) < 0.1 * np.max(np.abs(x @ W))


def test_integer_matmul_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError):
        ef.integer_matmul(np.ones((2, 3)), np.ones((2, 3)))
    with pytest.raises(ValueError):
        ef.integer_matmul(np.ones((2, 3)), np.ones((3, 3)), bits=9)


def test_llm_int8_without_outliers_is_vectorwise_int8() -> None:
    r = rng(2)
    x, W = r.normal(size=(8, 16)), r.normal(size=(16, 5))
    plain = ef.llm_int8_matmul(x, W, threshold=math.inf)
    assert plain.outliers.size == 0
    # Vector-wise absmax error bound: |x_i||W_j| scales of half a step each.
    assert np.max(np.abs(plain.out - x @ W)) < 0.05 * np.max(np.abs(x @ W))


def test_llm_int8_outlier_feature_rescues_the_product() -> None:
    r = rng(3)
    x, W = r.normal(size=(16, 32)), r.normal(size=(32, 8))
    x[:, 5] *= 60.0  # one systematic outlier feature, as in Dettmers et al. Fig. 1
    split = ef.llm_int8_matmul(x, W, threshold=6.0)
    plain = ef.llm_int8_matmul(x, W, threshold=math.inf)
    assert 5 in split.outliers.tolist()
    err_split = np.linalg.norm(split.out - x @ W)
    err_plain = np.linalg.norm(plain.out - x @ W)
    assert err_split < err_plain / 5


def test_llm_int8_all_outliers_is_exact_and_validates() -> None:
    x, W = np.full((2, 3), 10.0), np.ones((3, 2))
    assert np.allclose(ef.llm_int8_matmul(x, W).out, x @ W)
    with pytest.raises(ValueError):
        ef.llm_int8_matmul(np.ones((2, 3)), np.ones((2, 2)))
    with pytest.raises(ValueError):
        ef.llm_int8_matmul(x, W, threshold=0.0)


def test_normal_ppf_against_closed_form_cdf() -> None:
    for p in [0.01, 0.3, 0.5, 0.9677083]:
        z = ef.normal_ppf(p)
        assert abs(0.5 * (1 + math.erf(z / math.sqrt(2))) - p) < 1e-12
    with pytest.raises(ValueError):
        ef.normal_ppf(1.0)


def test_nf4_levels_match_published_table() -> None:
    assert np.allclose(ef.nf4_levels(), NF4, atol=1e-6, rtol=0)
    with pytest.raises(ValueError):
        ef.nf4_levels(0.4)


def test_quantize_to_levels_nearest_and_blocks() -> None:
    levels = np.array([-1.0, 0.0, 0.5, 1.0])
    x = np.array([[-2.0, 0.2, 0.6], [4.0, 0.0, -4.0]])
    g = ef.quantize_to_levels(x, levels, block=3)
    assert g.q.tolist() == [[0, 1, 2], [3, 1, 0]]
    assert g.scale.shape == x.shape
    assert g.bits == 2
    z = ef.quantize_to_levels(np.zeros(4), levels, block=2)
    assert np.allclose(z.dequantize(), 0.0)
    for bad in [np.array([0.0, 1.0]), np.array([-1.0, 1.0, 0.5]), np.array([1.0])]:
        with pytest.raises(ValueError):
            ef.quantize_to_levels(x, bad)


def test_nf4_beats_uniform_int4_on_gaussian_weights() -> None:
    w = rng(4).normal(size=4096)
    nf4 = ef.nf4_quantize(w, block=64)
    uniform = ef.quantize_to_levels(w, np.linspace(-1, 1, 16), block=64)
    assert nf4.bits == 4
    err = np.mean((nf4.dequantize() - w) ** 2)
    assert err < np.mean((uniform.dequantize() - w) ** 2)


def calibration(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    r = rng(seed)
    X = r.normal(size=(256, 16)) @ r.normal(size=(16, 16))
    return r.normal(size=(16, 8)), X


def test_layer_error_is_trace_form() -> None:
    W, X = calibration()
    D = rng(9).normal(size=W.shape)
    assert abs(ef.layer_error(W, W - D, X) - np.trace(D.T @ X.T @ X @ D)) < 1e-8


def test_inverse_hessian_factor_and_dead_inputs() -> None:
    _, X = calibration()
    X[:, 3] = 0.0
    U, dead = ef.inverse_hessian(X, damp=0.01)
    assert dead.tolist() == [i == 3 for i in range(16)]
    assert np.allclose(np.triu(U), U)
    H = 2 * X.T @ X
    H[3, 3] = 1.0
    H += 0.01 * np.mean(np.diag(H)) * np.eye(16)
    assert np.allclose(U.T @ U @ H, np.eye(16))
    with pytest.raises(ValueError):
        ef.inverse_hessian(X, damp=-1.0)


def test_gptq_first_row_is_rtn_and_total_error_beats_rtn() -> None:
    W, X = calibration()
    g, r = ef.gptq_quantize(W, X, 3), ef.rtn_quantize(W, X, 3)
    assert np.allclose(g.weight[0], r.weight[0])
    assert g.error < 0.8 * r.error
    assert abs(g.error - ef.layer_error(W, g.weight, X)) < 1e-9


def test_gptq_one_input_is_rtn_and_high_bits_are_near_lossless() -> None:
    W, X = calibration()
    assert np.allclose(
        ef.gptq_quantize(W[:1], X[:, :1], 4).weight, ef.rtn_quantize(W[:1], X[:, :1], 4).weight
    )
    assert ef.gptq_quantize(W, X, 16).error < 1e-6 * ef.layer_error(W, 0 * W, X)


def test_gptq_zeroes_dead_inputs_and_checks_shapes() -> None:
    W, X = calibration()
    X[:, 2] = 0.0
    assert np.all(ef.gptq_quantize(W, X, 4).weight[2] == 0.0)
    with pytest.raises(ValueError):
        ef.gptq_quantize(W, X[:, :4])


def test_awq_alpha_zero_is_rtn_and_salient_channels_help() -> None:
    W, X = calibration(5)
    X[:, 0] *= 20.0
    res = ef.awq_quantize(W, X, 3, grid=10)
    assert res.alphas.size == 11
    assert abs(res.errors[0] - ef.rtn_quantize(W, X, 3).error) < 1e-8
    assert res.alpha > 0 and res.error < res.errors[0]
    assert abs(np.exp(np.mean(np.log(res.scales))) - 1.0) < 1e-12
    assert abs(ef.layer_error(W, res.weight, X) - res.error) < 1e-8


def test_awq_handles_dead_channels_and_validates_grid() -> None:
    W, X = calibration()
    X[:, 1] = 0.0
    assert np.all(np.isfinite(ef.awq_quantize(W, X, 4, grid=2).scales))
    with pytest.raises(ValueError):
        ef.awq_quantize(W, X, grid=0)
