"""Forward-mode dual numbers and the staircase approximator (neural history modules)."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import (
    Dual,
    dual_exp,
    dual_log,
    dual_sin,
    dual_tanh,
    forward_gradient,
    jvp,
    staircase,
    sup_error,
)


def test_dual_arithmetic_closed_forms():
    x = Dual(2.0, 1.0)
    cases = [
        (x + 3, 5.0, 1.0),
        (3 + x, 5.0, 1.0),
        (x - 3, -1.0, 1.0),
        (3 - x, 1.0, -1.0),
        (-x, -2.0, -1.0),
        (x * x, 4.0, 4.0),
        (3 * x, 6.0, 3.0),
        (x / 4, 0.5, 0.25),
        (1 / x, 0.5, -0.25),
        (x**3, 8.0, 12.0),
        (x / x, 1.0, 0.0),
    ]
    for d, value, tangent in cases:
        assert abs(float(d.value) - value) < 1e-12 and abs(float(d.tangent) - tangent) < 1e-12
    assert "Dual" in repr(x)


def test_dual_elementary_functions():
    x = np.array([0.3, 1.7])
    for fn, f, df in [
        (dual_exp, np.exp, np.exp),
        (dual_log, np.log, lambda t: 1 / t),
        (dual_sin, np.sin, np.cos),
        (dual_tanh, np.tanh, lambda t: 1 - np.tanh(t) ** 2),
    ]:
        value, deriv = jvp(fn, x, np.ones(2))
        assert np.allclose(value, f(x)) and np.allclose(deriv, df(x))


def test_forward_gradient_matches_engine_reverse_mode():
    rng = np.random.default_rng(0)
    W1, W2 = rng.normal(size=(5, 4)), rng.normal(size=(4, 1))
    x0 = rng.normal(size=(3, 5))

    def f_dual(x):
        return dual_tanh(x @ W1) @ W2 * dual_exp(x @ W1 * 0.1).sum()

    def f_tensor(x):
        return nn.tanh(x @ W1) @ W2 * nn.exp(x @ W1 * 0.1).sum()

    fg = forward_gradient(lambda d: f_dual(d).sum(), x0)
    xt = nn.Tensor(x0, requires_grad=True)
    out = f_tensor(xt).sum()
    out.backward()
    assert fg.passes == x0.size
    assert abs(fg.value - out.item()) < 1e-10
    assert np.allclose(fg.grad, xt.grad)


def test_matmul_from_the_left_and_errors():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    value, tangent = jvp(lambda d: A @ d, np.ones(2), np.array([1.0, 0.0]))
    assert np.allclose(value, [3.0, 7.0]) and np.allclose(tangent, A[:, 0])
    with pytest.raises(TypeError, match="Dual"):
        jvp(lambda d: 1.0, np.ones(2), np.ones(2))  # type: ignore[arg-type, return-value]
    with pytest.raises(ValueError, match="scalar"):
        forward_gradient(lambda d: d, np.ones(2))


def test_staircase_error_falls_like_one_over_n():
    x = np.linspace(0, 2 * np.pi, 2001)
    errors = []
    for n in (8, 32, 128):
        net = staircase(np.sin, 0.0, 2 * np.pi, n)
        h = 2 * np.pi / n
        err = sup_error(net, np.sin, x)
        assert err <= 1.0 * h  # L = 1 for sine
        errors.append(err)
        grid = np.linspace(0, 2 * np.pi, n + 1)
        assert np.allclose(net(grid), np.sin(grid), atol=1e-8)  # the grid is matched
    assert errors[0] > 3 * errors[1] > 9 * errors[2]
    assert net.n_units == 128


def test_staircase_validation():
    with pytest.raises(ValueError, match="a < b"):
        staircase(np.sin, 1.0, 0.0, 4)
    net = staircase(np.sin, 0.0, 1.0, 4, steepness=5.0)
    assert net.steepness == 5.0
