"""The Tensor and its tape: construction, dtypes, the reverse sweep and ``no_grad``."""

import sys

import numpy as np
import pytest

import generativeaikit as lk

nn = lk.neural


def test_default_dtype_is_float64_and_non_floats_are_cast():
    t = nn.Tensor([1, 2, 3])
    assert t.dtype == np.float64
    assert (t.shape, t.ndim, t.size, len(t)) == ((3,), 1, 3, 3)
    assert nn.Tensor(np.arange(3)).dtype == np.float64
    assert nn.Tensor(np.array([True, False])).dtype == np.float64
    assert nn.Tensor(2.5).shape == ()
    assert not t.requires_grad and t.grad is None


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_float_dtypes_are_kept_without_a_copy_and_can_be_requested(dtype):
    x = np.ones(3, dtype=dtype)
    assert nn.Tensor(x).data is x
    assert nn.Tensor(x).dtype == dtype
    assert nn.Tensor([1.0, 2.0], dtype=dtype).dtype == dtype


@pytest.mark.parametrize(
    ("data", "dtype"),
    [(np.ones(2, dtype=np.complex128), None), ([1.0], np.int64), (np.array(["a"]), None)],
)
def test_non_float_dtypes_are_rejected(data, dtype):
    with pytest.raises(TypeError, match="dtype"):
        nn.Tensor(data, dtype=dtype)


def test_repr_item_numpy_and_detach():
    t = nn.Tensor([1.0, 2.0], requires_grad=True)
    assert repr(t) == "Tensor([1., 2.], requires_grad=True)"
    assert repr(nn.Tensor(1.0)) == "Tensor(1.)"
    assert nn.Tensor([3.0]).item() == 3.0
    assert t.numpy() is t.data
    d = t.detach()
    assert d.data is t.data and not d.requires_grad


def test_numpy_operands_defer_to_the_tensor():
    x = nn.Tensor([1.0, 2.0], requires_grad=True)
    y = np.array([3.0, 4.0]) * x
    assert isinstance(y, nn.Tensor)
    y.sum().backward()
    assert np.allclose(x.grad, [3.0, 4.0])


def test_shared_subexpressions_accumulate_gradients():
    # y = x*x + x uses x three times: dy/dx = 2x + 1.
    x = nn.Tensor([1.0, -2.0, 0.5], requires_grad=True)
    (x * x + x).sum().backward()
    assert np.allclose(x.grad, 2 * x.data + 1)


def test_an_operand_used_twice_in_one_op():
    x = nn.Tensor([1.0, -3.0], requires_grad=True)
    (x * x).sum().backward()
    assert np.allclose(x.grad, 2 * x.data)


def test_visualizers_module_imports():
    import generativeaikit.neural.visualizers.plots as plots

    assert plots.__all__ == []


def test_a_diamond_graph_is_swept_in_topological_order():
    # a feeds b and c, and both feed d: d = (2a)(a + 1), so dd/da = 4a + 2.
    a = nn.Tensor(3.0, requires_grad=True)
    b = a * 2.0
    c = a + 1.0
    d = b * c
    d.backward()
    assert abs(a.grad - 14.0) < 1e-12


def test_backward_needs_a_scalar_or_an_explicit_gradient():
    x = nn.Tensor([1.0, 2.0], requires_grad=True)
    y = x * 3.0
    with pytest.raises(ValueError, match="scalar"):
        y.backward()
    with pytest.raises(ValueError, match="shape"):
        y.backward(np.ones(3))
    y.backward(np.array([1.0, 10.0]))
    assert np.allclose(x.grad, [3.0, 30.0])


def test_backward_without_a_graph_raises():
    with pytest.raises(RuntimeError, match="requires_grad"):
        nn.Tensor(1.0).backward()


def test_leaf_gradients_accumulate_in_place_across_backward_calls():
    x = nn.Tensor([1.0, 2.0], requires_grad=True)
    (x * 2.0).sum().backward()
    first = x.grad
    (x * 3.0).sum().backward()
    assert x.grad is first
    assert np.allclose(x.grad, [5.0, 5.0])


def test_leaf_gradients_never_alias_each_other():
    x = nn.Tensor([1.0, 2.0], requires_grad=True)
    y = nn.Tensor([3.0, 4.0], requires_grad=True)
    (x + y).sum().backward()
    assert x.grad is not y.grad
    x.grad += 1.0
    assert np.allclose(y.grad, 1.0)


def test_a_leaf_used_as_the_root_gets_its_own_gradient():
    x = nn.Tensor(2.0, requires_grad=True)
    x.backward()
    assert x.grad == 1.0


def test_intermediate_gradients_are_dropped_unless_retained():
    x = nn.Tensor([1.0, 2.0], requires_grad=True)
    h = x * 2.0
    k = (x * 3.0).retain_grad()
    (h * k).sum().backward()
    assert h.grad is None
    assert np.allclose(k.grad, h.data)
    assert np.allclose(x.grad, 12.0 * x.data)


def test_gradients_match_each_leaf_dtype_under_mixed_precision():
    x = nn.Tensor(np.array([1.0, 2.0], dtype=np.float32), requires_grad=True)
    y = nn.Tensor(np.array([3.0, 4.0]), requires_grad=True)
    z = x * y
    assert z.dtype == np.float64
    z.sum().backward()
    assert x.grad.dtype == np.float32 and y.grad.dtype == np.float64
    assert np.allclose(x.grad, [3.0, 4.0])


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_python_scalars_keep_low_precision_dtypes(dtype):
    x = nn.Tensor(np.ones(2, dtype=dtype), requires_grad=True)
    y = (x * 2.0 + 1.0) / 3.0
    assert y.dtype == dtype
    y.sum().backward()
    assert x.grad.dtype == dtype


def test_a_deep_chain_does_not_recurse():
    x = nn.Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(3 * sys.getrecursionlimit()):
        y = y + 1.0
    y.backward()
    assert x.grad == 1.0


def test_constants_get_no_gradient():
    x = nn.Tensor([1.0, 2.0], requires_grad=True)
    c = nn.Tensor([5.0, 6.0])
    (x * c).sum().backward()
    assert c.grad is None
    assert np.allclose(x.grad, c.data)


def test_from_op_records_a_custom_vector_jacobian_product():
    x = nn.Tensor([1.0, 2.0], requires_grad=True)
    y = nn.Tensor.from_op(x.data**3, (x,), lambda g: (3.0 * g * x.data**2,))
    assert y.requires_grad
    y.sum().backward()
    assert np.allclose(x.grad, [3.0, 12.0])
    const = nn.Tensor.from_op(np.arange(2), (None,), lambda g: (None,))
    assert const.dtype == np.float64 and not const.requires_grad


def test_no_grad_builds_no_graph_and_restores_the_mode():
    x = nn.Tensor([1.0], requires_grad=True)
    assert nn.is_grad_enabled()
    with nn.no_grad():
        assert not nn.is_grad_enabled()
        with nn.no_grad():
            pass
        assert not nn.is_grad_enabled()
        y = x * 2.0
    assert nn.is_grad_enabled()
    assert not y.requires_grad
    with pytest.raises(KeyError), nn.no_grad():
        raise KeyError
    assert nn.is_grad_enabled()


def test_no_grad_works_as_a_decorator():
    @nn.no_grad()
    def double(t):
        return t * 2.0

    assert not double(nn.Tensor([1.0], requires_grad=True)).requires_grad
    assert nn.is_grad_enabled()
