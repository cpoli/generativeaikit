"""Planar flows and iterative Gaussianization."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import flows


def test_planar_u_hat_keeps_the_map_invertible() -> None:
    f = flows.PlanarFlow(3, rng=0)
    f.w.data[...] = [1.0, -2.0, 0.5]
    f.u.data[...] = -5.0 * f.w.data  # w.u = -26.25, far below -1
    assert float(f.w.data @ f.u_hat().data) >= -1.0 - 1e-9
    f.u.data[...] = [0.1, 0.0, 0.0]  # w.u = 0.1: already fine, but u_hat still moves it
    assert float(f.w.data @ f.u_hat().data) >= -1.0 - 1e-9


def test_planar_contracts_only_along_w() -> None:
    f = flows.PlanarFlow(2, rng=0)
    f.w.data[...] = [1.0, 0.0]
    z = np.random.default_rng(0).normal(size=(10, 2))
    x = f.inverse(z).data
    u, dx = f.u_hat().data, x - z
    assert np.allclose(dx[:, 0] * u[1] - dx[:, 1] * u[0], 0.0, atol=1e-12)


def test_gaussianity_is_small_for_gaussians_and_large_otherwise() -> None:
    gen = np.random.default_rng(0)
    assert flows.gaussianity(gen.normal(size=(20000, 2))) < 0.1
    assert flows.gaussianity(gen.exponential(size=(20000, 2))) > 3.0


@pytest.mark.parametrize("rotation", ["random", "pca", "none"])
def test_fit_gaussianization_lowers_nll_and_non_gaussianity(rotation: str) -> None:
    x = np.random.default_rng(0).exponential(size=(300, 2)) @ [[1.0, 0.5], [0.0, 1.0]]
    r = flows.fit_gaussianization(x, iterations=5, rotation=rotation, centers=300)
    assert r.nll.shape == r.gaussianity.shape == (5,)
    assert r.gaussianity[-1] < 0.1 * flows.gaussianity(x)
    assert r.nll[-1] < r.nll[0]
    z = r.flow.forward(x).data
    assert abs(flows.gaussianity(z) - r.gaussianity[-1]) < 1e-12
    # The recorded NLL is the flow's own exact NLL on its training data.
    assert abs(-flows.log_prob(r.flow, x).data.mean() - r.nll[-1]) < 1e-9


def test_fit_gaussianization_rejects_unknown_rotations() -> None:
    with pytest.raises(ValueError, match="rotation"):
        flows.fit_gaussianization(np.zeros((10, 2)), rotation="svd")


def test_marginal_layer_defaults_to_no_rotation_and_subsamples_centres() -> None:
    x = np.random.default_rng(0).exponential(size=(50, 2))
    f = flows.MarginalGaussianization(x, centers=20)
    assert np.array_equal(f.rotation, np.eye(2)) and f.centers.shape == (20, 2)
    z = f.forward(x).data
    assert np.all(np.diff(z[np.argsort(x[:, 0]), 0]) > 0)  # monotone per coordinate
