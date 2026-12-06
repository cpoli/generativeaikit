"""Normal CDF/quantile, brute-force Jacobians, assignment, sliced Wasserstein and grids."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import flows


def test_normal_cdf_known_values() -> None:
    assert np.allclose(
        flows.normal_cdf([-1.959963984540054, 0.0, 1.0]), [0.025, 0.5, 0.8413447460685429]
    )


@given(st.floats(1e-12, 1 - 1e-12))
@settings(max_examples=50, deadline=None)
def test_normal_ppf_inverts_the_cdf(u: float) -> None:
    assert abs(float(flows.normal_cdf(flows.normal_ppf(u))) - u) < 1e-10 * max(1.0, u / 1e-3)


def test_normal_ppf_tails_are_symmetric() -> None:
    lo, hi = flows.normal_ppf([1e-6, 1 - 1e-6])
    assert abs(lo + hi) < 1e-6 and abs(lo + 4.753424308822899) < 1e-6


def test_brute_force_jacobian_of_a_linear_map() -> None:
    A = np.array([[1.0, 2.0], [3.0, -1.0]])
    J = flows.brute_force_jacobian(lambda x: x @ A.T, np.ones((2, 2)))
    assert np.allclose(J, A[None])
    ld = flows.brute_force_log_det(lambda x: x @ A.T, np.ones((1, 2)))
    assert abs(ld[0] - math.log(7.0)) < 1e-8


@pytest.mark.parametrize("n", [1, 2, 3, 5, 6])
def test_linear_assignment_matches_brute_force(n: int) -> None:
    for seed in range(5):
        C = np.random.default_rng(seed).normal(size=(n, n))
        best = min(sum(C[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
        perm = flows.linear_assignment(C)
        assert sorted(perm.tolist()) == list(range(n))
        assert abs(C[np.arange(n), perm].sum() - best) < 1e-10


def test_linear_assignment_with_ties() -> None:
    perm = flows.linear_assignment(np.zeros((4, 4)))
    assert sorted(perm.tolist()) == [0, 1, 2, 3]


def test_linear_assignment_rejects_non_square() -> None:
    with pytest.raises(ValueError, match="square"):
        flows.linear_assignment(np.zeros((2, 3)))


def test_sliced_wasserstein_of_a_shift() -> None:
    x = np.random.default_rng(0).normal(size=(200, 2))
    # every projection of a shift by c moves each sorted point by c . theta
    d = flows.sliced_wasserstein(x, x + np.array([3.0, 0.0]), projections=500)
    assert abs(d - 3.0 / math.sqrt(2)) < 0.1
    with pytest.raises(ValueError, match="one shape"):
        flows.sliced_wasserstein(x, x[:10])


def test_binary_codes_enumerate_grid_cells() -> None:
    codes = flows.binary_codes([[-4.0, -4.0], [3.99, 0.0], [100.0, -100.0]], bits=2)
    assert codes.tolist() == [[0, 0, 0, 0], [1, 1, 1, 0], [1, 1, 0, 0]]


def test_grid_log_partition_of_a_gaussian() -> None:
    log_z = flows.grid_log_partition(lambda x: 0.5 * (x**2).sum(axis=1) / 4.0, lim=12.0)
    assert abs(log_z - math.log(2 * math.pi * 4.0)) < 1e-6
