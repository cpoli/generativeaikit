import numpy as np
import pytest

from generativeaikit import _validation as v


def test_integer():
    v.integer(3, "n", minimum=3)
    with pytest.raises(TypeError, match="n must be an integer, not bool"):
        v.integer(True, "n")
    with pytest.raises(ValueError, match="n must be an integer >= 1"):
        v.integer(0, "n", minimum=1)


def test_seed():
    v.seed(-5)
    with pytest.raises(TypeError, match="seed must be an integer, not float"):
        v.seed(1.0)


@pytest.mark.parametrize("p", [0, 0.5, 1])
def test_probability_accepts_unit_interval(p):
    v.probability(p, "p")


def test_probability_rejects():
    with pytest.raises(TypeError):
        v.probability(True, "p")
    with pytest.raises(ValueError, match=r"p must be in \[0, 1\]"):
        v.probability(1.5, "p")


def test_positive():
    v.positive(1e-9, "t")
    with pytest.raises(TypeError):
        v.positive("1", "t")
    for bad in (0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="positive and finite"):
            v.positive(bad, "t")


def test_array_returns_the_same_object():
    x = np.ones((2, 3))
    assert v.array(x, "x", ndim=2, shape=(2, None), kind="f") is x
    assert v.array(np.array([1, 2]), "ids", kind="iu").dtype.kind == "i"


def test_array_rejects_non_arrays():
    with pytest.raises(TypeError, match="x must be a numpy array, not list"):
        v.array([1.0], "x")


def test_array_checks_ndim_and_shape():
    with pytest.raises(ValueError, match="x must have 1 dimensions, not 2"):
        v.array(np.zeros((1, 1)), "x", ndim=1)
    with pytest.raises(ValueError, match="axis 1"):
        v.array(np.zeros((2, 3)), "x", shape=(2, 4))
    with pytest.raises(ValueError, match="contradicts"):
        v.array(np.zeros(2), "x", ndim=2, shape=(2,))
    assert v.array(np.zeros(2), "x", ndim=1, shape=(2,)).shape == (2,)


def test_array_checks_dtype_kind():
    with pytest.raises(TypeError, match="dtype kind in 'f'"):
        v.array(np.arange(3), "x", kind="f")


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_array_rejects_non_finite_floats_unless_allowed(bad):
    with pytest.raises(ValueError, match="x must be finite"):
        v.array(np.array([0.0, bad]), "x")
    with pytest.raises(ValueError, match="x must be finite"):
        v.array(np.array([0j, complex(bad, 0)]), "x")
    assert not np.isfinite(v.array(np.array([bad]), "x", finite=False)).any()


def test_array_finiteness_ignores_integer_arrays():
    assert v.array(np.array([1, 2]), "x").sum() == 3
