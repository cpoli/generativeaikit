import numpy as np
import pytest

from generativeaikit.datasets import (
    Points2D,
    checkerboard,
    gaussian_mixture,
    moons,
    rings,
    spirals,
)


def _grid_integral(log_density, lim, m=401):
    g = np.linspace(-lim, lim, m)
    xx, yy = np.meshgrid(g, g)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
    dens = np.exp(log_density(pts))
    return dens.sum() * (g[1] - g[0]) ** 2


@pytest.mark.parametrize(
    "make",
    [
        lambda s: moons(500, seed=s),
        lambda s: spirals(500, seed=s),
        lambda s: rings(500, seed=s),
        lambda s: gaussian_mixture(500, seed=s),
        lambda s: checkerboard(500, seed=s),
    ],
)
def test_points_shape_labels_and_seeding(make):
    p = make(0)
    assert isinstance(p, Points2D)
    assert p.x.shape == (500, 2) and p.labels.shape == (500,)
    assert p.x.dtype == np.float64 and np.isfinite(p.x).all()
    assert np.array_equal(p.x, make(0).x)
    assert not np.array_equal(p.x, make(1).x)


def test_moons_and_spirals_have_no_closed_form_density():
    assert moons(10, seed=0).log_density is None
    assert spirals(10, seed=0).log_density is None
    m = moons(1000, noise=0.0, seed=0)
    upper = m.x[m.labels == 0]
    assert np.allclose(np.hypot(*upper.T), 1)
    lower = m.x[m.labels == 1]
    assert np.allclose(np.hypot(lower[:, 0] - 1, lower[:, 1] - 0.5), 1)
    s = spirals(1000, noise=0.0, arms=3, seed=0)
    assert set(s.labels.tolist()) == {0, 1, 2}


def test_gaussian_mixture_density_integrates_to_one_and_matches_closed_form():
    p = gaussian_mixture(2000, k=4, radius=2.0, scale=0.3, seed=0)
    assert p.log_density is not None
    assert abs(_grid_integral(p.log_density, 4) - 1) < 1e-3
    means = 2.0 * np.stack([np.cos(np.arange(4) * np.pi / 2), np.sin(np.arange(4) * np.pi / 2)], 1)
    x = np.array([[0.1, -0.2]])
    d2 = ((x - means) ** 2).sum(1)
    expected = np.log(np.mean(np.exp(-d2 / (2 * 0.09)) / (2 * np.pi * 0.09)))
    assert abs(p.log_density(x)[0] - expected) < 1e-10
    # samples sit near their component means
    assert np.abs(p.x - means[p.labels]).mean() < 0.3


def test_rings_density_integrates_to_one_and_explains_the_samples():
    p = rings(4000, radii=(0.5, 1.5), noise=0.1, seed=0)
    assert p.log_density is not None
    assert abs(_grid_integral(p.log_density, 2.5, 600) - 1) < 2e-3
    # a narrow-noise ring has its density concentrated at its radius
    r = np.hypot(*p.x.T)
    assert np.abs(r - np.array([0.5, 1.5])[p.labels]).mean() < 0.1
    near = p.log_density(np.array([[0.0, 1.5], [0.0, 1.0]]))
    assert near[0] > near[1]


def test_rings_density_handles_noise_large_enough_to_cross_the_origin():
    p = rings(2000, radii=(0.2,), noise=0.4, seed=0)
    # the density has a 1/rho singularity at the origin, so integrate in polar coordinates
    rho = np.linspace(1e-6, 4.0, 200_001)
    radial = np.exp(p.log_density(np.stack([rho, np.zeros_like(rho)], axis=1))) * 2 * np.pi * rho
    assert abs(radial.sum() * (rho[1] - rho[0]) - 1) < 1e-4
    # the density is rotation invariant
    angle = np.array([0.3, 2.0, 4.0])
    pts = 0.7 * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    assert np.allclose(p.log_density(pts), p.log_density(pts)[0])


def test_checkerboard_is_uniform_on_alternating_cells():
    p = checkerboard(4000, cells=4, seed=0)
    assert p.log_density is not None
    assert (np.abs(p.x) <= 2).all()
    cell = np.floor(p.x + 2).astype(int)
    assert ((cell[:, 0] + cell[:, 1]) % 2 == 0).all()
    assert np.allclose(p.log_density(p.x), np.log(1 / 8))
    assert p.log_density(np.array([[0.5, -0.5], [3.0, 0.0]])).tolist() == [-np.inf, -np.inf]
    assert abs(_grid_integral(p.log_density, 2, 400) - 1) < 2e-2


def test_distributions_reject_bad_arguments():
    with pytest.raises(ValueError):
        moons(0, seed=0)
    with pytest.raises(ValueError):
        rings(10, radii=(), seed=0)
    with pytest.raises(ValueError):
        gaussian_mixture(10, k=0, seed=0)
    with pytest.raises(ValueError):
        checkerboard(10, cells=3, seed=0)
    with pytest.raises(ValueError):
        spirals(10, arms=0, seed=0)
    with pytest.raises(ValueError):
        rings(10, radii=(-1.0,), seed=0)
