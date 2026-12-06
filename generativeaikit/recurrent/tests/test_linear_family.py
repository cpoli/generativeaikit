"""Every linear-recurrent layer: the recurrent form equals the parallel or chunked one."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import recurrent as rc
from generativeaikit.recurrent.utils.checks import per_step


def qkv(T=11, dk=4, dv=3, seed=0, unit=False):
    rng = np.random.default_rng(seed)
    q, k, v = rng.normal(size=(T, dk)), rng.normal(size=(T, dk)), rng.normal(size=(T, dv))
    if unit:
        k /= np.linalg.norm(k, axis=1, keepdims=True)
    return q, k, v


# linear attention -------------------------------------------------------------


@pytest.mark.parametrize("feature", ["elu", "identity"])
@pytest.mark.parametrize("normalize", [True, False])
def test_linear_attention_recurrent_equals_parallel(feature, normalize):
    q, k, v = qkv()
    if feature == "identity" and normalize:
        q, k = np.abs(q), np.abs(k)  # keep the normalizer away from zero
    rec = rc.linear_attention_recurrent(q, k, v, feature, normalize)
    par = rc.linear_attention_parallel(q, k, v, feature, normalize)
    assert np.allclose(rec.outputs, par)
    fk = rc.feature_map(k, feature)
    assert np.allclose(rec.state, fk.T @ v)


def test_feature_map_positive_and_unknown():
    x = np.linspace(-5, 5, 11)
    assert np.all(rc.feature_map(x) > 0)
    assert np.allclose(rc.feature_map(x)[x > 0], x[x > 0] + 1)
    with pytest.raises(ValueError):
        rc.feature_map(x, "relu")


def test_softmax_attention_first_row_and_uniform():
    q, k, v = qkv()
    out = rc.softmax_attention(q, k, v)
    assert np.allclose(out[0], v[0])
    # zero queries give a uniform average of the prefix
    flat = rc.softmax_attention(np.zeros_like(q), k, v, scale=1.0)
    assert np.allclose(flat, np.cumsum(v, 0) / np.arange(1, 12)[:, None])


def test_fast_weights_store_orthogonal_pairs_exactly():
    k = np.eye(4)
    v = np.arange(8.0).reshape(4, 2)
    res = rc.fast_weights(k, k, v)
    assert np.allclose(res.state, v)
    # a query for an old key still reads its value
    assert np.allclose(k[0] @ res.state, v[0])


def test_qkv_shape_errors():
    q, k, v = qkv()
    with pytest.raises(ValueError):
        rc.linear_attention_parallel(q[:, :2], k, v)
    with pytest.raises(ValueError):
        rc.linear_attention_parallel(q, k, v[:3])


def test_per_step_errors():
    with pytest.raises(ValueError):
        per_step(np.ones(3), "b", 4, 0, 1)
    with pytest.raises(ValueError):
        per_step(3.0, "b", 4, 0, 1)
    assert per_step(np.array([0.5, 1.0]), "b", 2, 0, 1).tolist() == [0.5, 1.0]


# delta rule -------------------------------------------------------------------


@settings(max_examples=20, deadline=None)
@given(
    T=st.integers(1, 13),
    chunk=st.integers(1, 6),
    seed=st.integers(0, 10_000),
    beta=st.floats(0.0, 1.5),
)
def test_delta_rule_chunked_equals_recurrent(T, chunk, seed, beta):
    q, k, v = qkv(T, seed=seed, unit=True)
    betas = np.random.default_rng(seed).uniform(0, beta, size=T)
    S0 = np.random.default_rng(seed + 1).normal(size=(4, 3))
    rec = rc.delta_rule_recurrent(q, k, v, betas, S0=S0)
    chk = rc.delta_rule_chunked(q, k, v, betas, chunk, S0=S0)
    assert np.allclose(rec.outputs, chk.outputs) and np.allclose(rec.state, chk.state)


def test_delta_rule_overwrites_where_linear_attention_accumulates():
    k = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    v = np.array([[1.0], [2.0], [3.0]])
    delta = rc.delta_rule_recurrent(k, k, v)
    assert np.allclose(delta.state, [[3.0], [2.0]])  # key 0 now holds its newest value
    additive = rc.fast_weights(k, k, v)
    assert np.allclose(additive.state, [[4.0], [2.0]])  # values pile up


def test_delta_rule_is_least_squares_gradient_step():
    # S_t = S - beta * d/dS (1/2 ||k S - v||^2)
    q, k, v = qkv(1, unit=False)
    S0 = np.random.default_rng(2).normal(size=(4, 3))
    out = rc.delta_rule_recurrent(q, k, v, 0.3, S0=S0)
    grad = np.outer(k[0], k[0] @ S0 - v[0])
    assert np.allclose(out.state, S0 - 0.3 * grad)


def test_delta_rule_checks():
    q, k, v = qkv()
    with pytest.raises(ValueError):
        rc.delta_rule_recurrent(q, k, v, 3.0)
    with pytest.raises(ValueError):
        rc.delta_rule_recurrent(q, k, v, S0=np.zeros((2, 2)))
    with pytest.raises(ValueError):
        rc.delta_rule_chunked(q, k, v, chunk=0)


@pytest.mark.parametrize("chunk", [1, 3, 5, 20])
def test_gated_delta_chunked_equals_recurrent(chunk):
    q, k, v = qkv(13, unit=True)
    rng = np.random.default_rng(3)
    alpha, beta = rng.uniform(0.6, 1.0, 13), rng.uniform(0, 1, 13)
    rec = rc.gated_delta_recurrent(q, k, v, alpha, beta)
    chk = rc.gated_delta_chunked(q, k, v, alpha, beta, chunk)
    assert np.allclose(rec.outputs, chk.outputs) and np.allclose(rec.state, chk.state)


def test_gated_delta_reduces_to_delta_and_retention():
    q, k, v = qkv(9, unit=True)
    assert np.allclose(
        rc.gated_delta_recurrent(q, k, v, 1.0, 0.7).outputs,
        rc.delta_rule_recurrent(q, k, v, 0.7).outputs,
    )
    # beta = 0 with a decay erases everything
    assert np.allclose(rc.gated_delta_recurrent(q, k, v, 0.5, 0.0).state, 0.0)


def test_gated_delta_rejects_zero_alpha():
    q, k, v = qkv()
    for fn in (rc.gated_delta_recurrent, rc.gated_delta_chunked):
        with pytest.raises(ValueError):
            fn(q, k, v, 0.0)


# EFLA -------------------------------------------------------------------------


def _expm_sym(M):
    w, U = np.linalg.eigh(M)
    return (U * np.exp(w)) @ U.T


def _flow_integral(A, beta):
    """int_0^beta exp(-sA) ds for symmetric PSD A, by eigendecomposition."""
    w, U = np.linalg.eigh(A)
    f = np.where(w > 1e-12, -np.expm1(-beta * w) / np.where(w > 1e-12, w, 1), beta)
    return (U * f) @ U.T


def test_efla_step_is_the_exact_flow():
    q, k, v = qkv(1, unit=False)
    k = 2.5 * k
    beta = 0.8
    A = np.outer(k[0], k[0])
    exact = _expm_sym(-beta * A) @ np.zeros((4, 3)) + _flow_integral(A, beta) @ np.outer(k[0], v[0])
    assert np.allclose(rc.efla_recurrent(q, k, v, beta).state, exact)
    # from a nonzero state the homogeneous part is exp(-beta A) S0
    S0 = np.random.default_rng(1).normal(size=(4, 3))
    alpha = rc.efla_rate(k, beta)[0]
    assert np.allclose(_expm_sym(-beta * A), np.eye(4) - alpha * A)
    assert np.allclose((np.eye(4) - alpha * A) @ S0, _expm_sym(-beta * A) @ S0)


def test_efla_rate_limits():
    k = np.array([[0.0, 0.0], [1e-4, 0.0], [10.0, 0.0]])
    a = rc.efla_rate(k, 0.5)
    assert a[0] == 0.5
    assert abs(a[1] - 0.5) < 1e-8  # small keys: the delta rule
    assert abs(a[2] - (1 - np.exp(-50)) / 100) < 1e-15  # saturates at 1 / ||k||^2
    lam = 0.09
    b = 0.1
    approx = b - 0.5 * b**2 * lam
    assert abs(rc.efla_rate(np.array([[0.3, 0.0]]), b)[0] - approx) < b**3 * lam**2


@pytest.mark.parametrize("chunk", [1, 4, 7])
def test_efla_chunked_equals_recurrent(chunk):
    q, k, v = qkv(12)
    rec = rc.efla_recurrent(q, 3 * k, v, 2.0)
    chk = rc.efla_chunked(q, 3 * k, v, 2.0, chunk)
    assert np.allclose(rec.outputs, chk.outputs) and np.allclose(rec.state, chk.state)


def test_efla_stays_bounded_where_delta_rule_diverges():
    # one key written many times with beta * ||k||^2 = 3 > 2
    T = 40
    k = np.tile([[np.sqrt(3.0), 0.0]], (T, 1))
    v = np.ones((T, 1))
    S0 = np.array([[5.0], [0.0]])
    delta = rc.delta_rule_recurrent(k, k, v, 1.0, S0=S0)
    assert np.abs(delta.state).max() > 1e6
    efla = rc.efla_recurrent(k, k, v, 1.0)
    assert np.allclose(efla.state[0, 0] * np.sqrt(3.0), 1.0)  # k S = v exactly reached


def test_efla_rejects_negative_beta():
    q, k, v = qkv()
    with pytest.raises(ValueError):
        rc.efla_rate(k, -1.0)


# retention --------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 3, 4, 11, 50])
@pytest.mark.parametrize("gamma", [1.0, 0.9, 0.0])
def test_retention_three_forms_agree(chunk, gamma):
    q, k, v = qkv(11)
    rec = rc.retention_recurrent(q, k, v, gamma)
    par = rc.retention_parallel(q, k, v, gamma)
    chk = rc.retention_chunkwise(q, k, v, gamma, chunk)
    assert np.allclose(rec.outputs, par) and np.allclose(rec.outputs, chk.outputs)
    assert np.allclose(rec.state, chk.state)


def test_retention_gamma_one_is_unnormalized_linear_attention():
    q, k, v = qkv()
    assert np.allclose(rc.retention_parallel(q, k, v, 1.0), rc.fast_weights(q, k, v).outputs)


def test_retention_checks_and_decays():
    q, k, v = qkv()
    with pytest.raises(ValueError):
        rc.retention_recurrent(q, k, v, 1.5)
    d = rc.retnet_decays(4)
    assert np.all(np.diff(d) > 0) and abs(d[0] - 31 / 32) < 1e-15
    assert np.allclose(rc.decay_mask(4, 0.5).sum(1), [1, 1.5, 1.75, 1.875])


# RWKV -------------------------------------------------------------------------


def test_wkv_recurrent_equals_parallel():
    rng = np.random.default_rng(4)
    k, v = rng.normal(size=(15, 3)) * 5, rng.normal(size=(15, 3))
    w, u = np.array([0.0, 0.3, 2.0]), np.array([0.5, -1.0, 0.0])
    rec = rc.wkv_recurrent(k, v, w, u)
    par = rc.wkv_parallel(k, v, w, u)
    assert np.allclose(rec.outputs, par)
    assert np.allclose(rec.outputs[0], v[0])  # the first step sees only itself


def test_wkv_is_stable_for_huge_keys():
    k = np.array([[800.0], [-800.0], [900.0]])
    v = np.array([[1.0], [2.0], [3.0]])
    out = rc.wkv_recurrent(k, v, np.array([0.1]), np.array([0.0])).outputs
    assert np.all(np.isfinite(out)) and np.allclose(out[:, 0], [1.0, 1.0, 3.0])


def test_wkv_checks():
    k = np.zeros((3, 2))
    with pytest.raises(ValueError):
        rc.wkv_recurrent(k, k, np.zeros(3), np.zeros(2))
    with pytest.raises(ValueError):
        rc.wkv_parallel(k, k, -np.ones(2), np.zeros(2))


# SSD (Mamba-2) ----------------------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 3, 4, 13])
def test_ssd_three_forms_agree(chunk):
    rng = np.random.default_rng(5)
    x, B, C = rng.normal(size=(13, 3)), rng.normal(size=(13, 4)), rng.normal(size=(13, 4))
    a = np.exp(-rng.uniform(0, 1, 13))
    rec = rc.ssd_recurrent(x, a, B, C)
    quad = rc.ssd_quadratic(x, a, B, C)
    chk = rc.ssd_chunked(x, a, B, C, chunk)
    assert np.allclose(rec.outputs, quad) and np.allclose(rec.outputs, chk.outputs)
    assert np.allclose(rec.state, chk.state)


def test_ssd_with_constant_decay_is_retention():
    q, k, v = qkv()
    assert np.allclose(rc.ssd_quadratic(v, 0.8, k, q), rc.retention_parallel(q, k, v, 0.8))


def test_ssd_rejects_zero_decay_and_mask_values():
    q, k, v = qkv()
    with pytest.raises(ValueError):
        rc.ssd_recurrent(v, 0.0, k, q)
    L = rc.segsum_mask(np.array([0.5, 0.5, 0.5]))
    assert np.allclose(L, rc.decay_mask(3, 0.5))


# Mamba ------------------------------------------------------------------------


def mamba_inputs(T=12, D=3, N=4, seed=6):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(T, D))
    delta = rc.softplus(rng.normal(size=(T, D)))
    A = -np.exp(rng.normal(size=(D, N)))
    B, C = rng.normal(size=(T, N)), rng.normal(size=(T, N))
    return x, delta, A, B, C


def test_selective_scan_loop_equals_parallel_scan():
    args = mamba_inputs()
    loop = rc.selective_scan(*args)
    par = rc.selective_scan_parallel(*args)
    assert np.allclose(loop.outputs, par.outputs) and np.allclose(loop.state, par.state)


def test_selective_scan_is_ssd_with_one_channel_and_scalar_decay():
    x, delta, A, B, C = mamba_inputs(D=1)
    A = np.full((1, 4), -0.7)
    ys = rc.selective_scan(x, delta, A, B, C).outputs
    ssd = rc.ssd_recurrent(delta * x, np.exp(-0.7 * delta[:, 0]), B, C).outputs
    assert np.allclose(ys, ssd)


def test_selection_large_delta_resets_zero_delta_ignores():
    T = 6
    x = np.arange(1.0, T + 1)[:, None]
    A = -np.ones((1, 1))
    one = np.ones((T, 1))
    reset = rc.selective_scan(x, np.full((T, 1), 50.0), A, one, one).outputs[:, 0]
    assert np.allclose(reset, 50 * x[:, 0])  # only the current token survives
    delta = np.zeros((T, 1))
    delta[0] = 1.0
    keep = rc.selective_scan(x, delta, A, one, one).outputs[:, 0]
    assert np.allclose(keep, 1.0)  # zero step: state frozen, input ignored


def test_associative_scan_property():
    rng = np.random.default_rng(7)
    for T in (1, 2, 5, 16, 17):
        a, b = rng.uniform(0, 1, (T, 2)), rng.normal(size=(T, 2))
        h, ref = np.zeros(2), []
        for t in range(T):
            h = a[t] * h + b[t]
            ref.append(h)
        assert np.allclose(rc.associative_scan(a, b), ref)
    with pytest.raises(ValueError):
        rc.associative_scan(np.ones(3), np.ones(2))


def test_selective_scan_checks():
    x, delta, A, B, C = mamba_inputs()
    with pytest.raises(ValueError):
        rc.selective_scan(x, delta, A, B[:, :2], C)
    with pytest.raises(ValueError):
        rc.selective_scan(x, -delta, A, B, C)


# S4 / HiPPO -------------------------------------------------------------------


def test_ssm_recurrence_equals_convolution():
    A, B = hippo_lti = rc.hippo_legs(8)
    Ab, Bb = rc.discretize_bilinear(A, B, 0.1)
    C = np.random.default_rng(8).normal(size=8)
    u = np.random.default_rng(9).normal(size=40)
    rec = rc.ssm_recurrent(Ab, Bb, C, u)
    K = rc.ssm_kernel(Ab, Bb, C, 40)
    assert np.allclose(rec.outputs, rc.ssm_convolution(K, u))
    assert np.allclose(rec.outputs, np.convolve(K, u)[:40])
    assert hippo_lti[0].shape == (8, 8)


def test_bilinear_is_stable_and_zoh_matches_closed_form():
    A, B = rc.hippo_legs(6)
    Ab, _ = rc.discretize_bilinear(A, B, 0.5)
    assert np.abs(np.linalg.eigvals(Ab)).max() < 1
    a = -np.array([1.0, 2.0])
    Ab, Bb = rc.discretize_zoh_diagonal(a, np.ones(2), 0.1)
    assert np.allclose(np.diag(Ab), np.exp(0.1 * a))
    # ZOH is exact for a constant input: h(dt) = (e^{a dt} - 1)/a
    assert np.allclose(Bb, (np.exp(0.1 * a) - 1) / a)
    with pytest.raises(ValueError):
        rc.discretize_zoh_diagonal(np.array([0.0]), np.ones(1), 0.1)


def test_hippo_keeps_constant_exactly_and_tracks_history():
    c = rc.hippo_project(np.full(50, 3.0), 6)
    assert np.allclose(c[-1], [3, 0, 0, 0, 0, 0])
    T = 400
    t = np.arange(T)
    f = np.sin(2 * np.pi * t / T)
    c = rc.hippo_project(f, 24)[-1]
    rec = rc.legendre_reconstruct(c, (t + 0.5) / T)
    assert np.sqrt(np.mean((rec - f) ** 2)) < 0.05
