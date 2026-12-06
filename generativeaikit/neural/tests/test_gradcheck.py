"""gradcheck: passes correct VJPs, catches wrong ones, and validates its arguments."""

import numpy as np
import pytest

import generativeaikit as lk

nn = lk.neural


def test_a_correct_vjp_passes_and_reports_both_gradients():
    x = nn.Tensor(np.array([1.0, 2.0, 3.0], dtype=np.float32), requires_grad=True)
    result = nn.gradcheck(lambda t: t**3, [x])
    assert result.passed
    assert result.max_abs_error < 1e-6 and result.max_rel_error < 1e-6
    assert result.analytic[0].dtype == result.numeric[0].dtype == np.float64
    assert np.allclose(result.analytic[0], result.numeric[0])
    assert x.grad is None, "gradcheck works on float64 copies"


def test_a_wrong_vjp_fails():
    def bad_square(t):
        return nn.Tensor.from_op(t.data**2, (t,), lambda g: (g * t.data,))  # missing the 2

    result = nn.gradcheck(bad_square, [nn.Tensor([1.0, -2.0], requires_grad=True)])
    assert not result.passed
    assert result.max_abs_error > 0.1


def test_only_inputs_that_require_grad_are_checked():
    x = nn.Tensor([1.0, 2.0], requires_grad=True)
    c = nn.Tensor([3.0, 4.0])
    result = nn.gradcheck(lambda a, b: a * b, [x, c])
    assert result.passed and len(result.analytic) == 1
    assert np.allclose(result.analytic[0], result.numeric[0])


def test_an_unused_input_or_a_constant_output_has_zero_gradient():
    x = nn.Tensor([1.0], requires_grad=True)
    y = nn.Tensor([2.0], requires_grad=True)
    assert nn.gradcheck(lambda a, b: a * 2.0, [x, y]).passed
    assert nn.gradcheck(lambda a: nn.Tensor([5.0]), [x]).passed


def test_gradcheck_enables_grad_inside_no_grad():
    with nn.no_grad():
        assert nn.gradcheck(nn.tanh, [nn.Tensor([0.3], requires_grad=True)]).passed


def test_result_is_frozen():
    result = nn.gradcheck(nn.exp, [nn.Tensor([0.0], requires_grad=True)])
    assert isinstance(result, nn.GradcheckResult)
    with pytest.raises(AttributeError):
        result.passed = False  # type: ignore[misc]


@pytest.mark.parametrize(
    ("fn", "inputs", "kwargs", "error"),
    [
        (1, [nn.Tensor([1.0], requires_grad=True)], {}, TypeError),
        (nn.exp, [], {}, ValueError),
        (nn.exp, [np.ones(1)], {}, TypeError),
        (nn.exp, [nn.Tensor([1.0])], {}, ValueError),
        (lambda t: t.data, [nn.Tensor([1.0], requires_grad=True)], {}, TypeError),
        (nn.exp, [nn.Tensor([1.0], requires_grad=True)], {"eps": 0.0}, ValueError),
        (nn.exp, [nn.Tensor([1.0], requires_grad=True)], {"atol": -1.0}, ValueError),
        (nn.exp, [nn.Tensor([1.0], requires_grad=True)], {"rtol": "x"}, TypeError),
        (nn.exp, [nn.Tensor([1.0], requires_grad=True)], {"seed": 1.5}, TypeError),
    ],
)
def test_bad_arguments(fn, inputs, kwargs, error):
    with pytest.raises(error):
        nn.gradcheck(fn, inputs, **kwargs)
