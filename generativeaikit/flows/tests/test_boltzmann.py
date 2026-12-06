"""Boltzmann generators on the 2D double well."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import flows


def test_free_energy_matches_an_independent_quadrature() -> None:
    x = np.linspace(-6, 6, 200001)
    u = x**4 / 4 - 2 * x**2 + 0.5 * x
    p = np.exp(-(u - u.min()))
    want = -np.log(p[x > 0].sum() / p[x < 0].sum())
    assert abs(flows.double_well_free_energy() - want) < 1e-4  # the x = 0 cut costs O(dx)
    assert abs(flows.double_well_free_energy(lim=8, n=40001) - want) < 1e-4


def test_well_samples_follow_the_boltzmann_density() -> None:
    both = flows.well_samples(40000, "both", seed=0)
    right = (both[:, 0] > 0).mean()
    assert abs(-np.log(right / (1 - right)) - flows.double_well_free_energy()) < 0.1
    assert abs(both[:, 1].var() - 1.0) < 0.05
    assert (flows.well_samples(100, "right", seed=1)[:, 0] > 0).all()
    gen = np.random.default_rng(3)
    assert np.allclose(
        flows.well_samples(5, seed=gen), flows.well_samples(5, seed=np.random.default_rng(3))
    )
    with pytest.raises(ValueError, match="side"):
        flows.well_samples(5, "middle")


def test_reweighting_an_exact_sampler_has_full_ess() -> None:
    # q = N(0, I) and u = |x|^2/2 has exp(-u)/q constant: ESS 1 and F = 0 by symmetry.
    r = flows.reweight(flows.Scaling(2), lambda x: (x * x).sum(axis=1) * 0.5, n=20000)
    assert abs(r.ess - 1.0) < 1e-12
    assert np.ptp(r.log_weights) < 1e-12
    assert abs(r.free_energy) < 0.05 and abs(r.right_fraction - 0.5) < 0.02
    assert r.samples.shape == (20000, 2)


def test_fit_boltzmann_mixes_ml_and_kl() -> None:
    data = flows.well_samples(256, "left", seed=0)
    f = flows.FlowSequence(flows.coupling_stack(2, 4, hidden=[16], seed=0))
    ml = flows.fit_boltzmann(f, flows.double_well_energy, data, steps=60, batch=64, w_kl=0.0)
    assert ml.losses[-10:].mean() < ml.losses[:5].mean()
    g = flows.FlowSequence(flows.coupling_stack(2, 4, hidden=[16], seed=0))
    kl = flows.fit_boltzmann(g, flows.double_well_energy, data, steps=60, batch=64, w_ml=0.0)
    assert kl.losses[-10:].mean() < kl.losses[:5].mean()
    assert (
        kl.losses[-10:].mean()
        > -np.log(
            np.exp(
                -flows.double_well_energy(
                    np.stack(
                        np.meshgrid(np.linspace(-4, 4, 401), np.linspace(-4, 4, 401)), -1
                    ).reshape(-1, 2)
                ).data
            ).sum()
            * 0.02**2
        )
        - 0.05
    )  # reverse KL is bounded below by -log Z
