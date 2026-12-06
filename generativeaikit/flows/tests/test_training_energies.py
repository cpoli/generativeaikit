"""Energies and the reverse-KL objective."""

from __future__ import annotations

import math

import numpy as np

from generativeaikit import flows
from generativeaikit import neural as nn


def test_double_well_closed_form_and_minima() -> None:
    x = np.random.default_rng(0).normal(size=(5, 2))
    a, b, c, d = 1.0, 4.0, 0.5, 1.0
    want = a * x[:, 0] ** 4 / 4 - b * x[:, 0] ** 2 / 2 + c * x[:, 0] + d * x[:, 1] ** 2 / 2
    assert np.allclose(flows.double_well_energy(x).data, want)
    grid = np.linspace(-3, 3, 60001)
    u = flows.double_well_energy(np.stack([grid, 0 * grid], 1)).data
    left, right = u[grid < 0].min(), u[grid > 0].min()
    assert left < right  # the tilt c > 0 makes the left well deeper
    assert flows.double_well_energy([[1.0, 2.0]], a=0, b=0, c=0, d=2).data[0] == 4.0


def test_ring_energy_is_lowest_on_the_ring_near_the_bumps() -> None:
    angles = np.linspace(0, 2 * np.pi, 9)[:-1]
    ring = flows.ring_energy(2 * np.stack([np.cos(angles), np.sin(angles)], 1)).data
    assert ring.argmin() in (0, 4)
    assert flows.ring_energy([[0.0, 0.0]]).data[0] > ring.max()
    assert np.allclose(
        flows.ring_energy(nn.Tensor([[1.0, 1.0]])).data, flows.ring_energy([[1, 1]]).data
    )


def test_reverse_kl_loss_closed_form_for_a_scaling_flow() -> None:
    # q = N(0, s^2 I) through Scaling; u = |x|^2 / 2. KL + log Z = E[log q + u]:
    # E[log q] = -d/2 log(2 pi) - d log s - d/2 and E[u] = d s^2 / 2.
    f = flows.Scaling(2)
    s = 1.7
    f.log_scale.data[...] = -math.log(s)  # forward divides data by s
    z = np.random.default_rng(0).normal(size=(200000, 2))
    loss = flows.reverse_kl_loss(f, lambda x: (x * x).sum(axis=1) * 0.5, z).item()
    want = -math.log(2 * math.pi) - 2 * math.log(s) - 1 + s * s
    assert abs(loss - want) < 0.02


def test_fit_reverse_kl_approaches_minus_log_z() -> None:
    u = lambda x: ((x - 1.0) * (x - 1.0)).sum(axis=1) * 0.5  # noqa: E731
    f = flows.FlowSequence(flows.coupling_stack(2, 2, hidden=[8], seed=0))
    r = flows.fit_reverse_kl(f, u, steps=150, batch=64, lr=2e-2)
    assert r.losses[-20:].mean() < r.losses[:5].mean()
    assert abs(r.losses[-20:].mean() + math.log(2 * math.pi)) < 0.1
    assert r.seconds > 0
