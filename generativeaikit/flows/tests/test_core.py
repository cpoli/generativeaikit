"""Flow base class, FlowSequence, densities and sampling."""

from __future__ import annotations

import math

import numpy as np
import pytest

from generativeaikit import flows
from generativeaikit import neural as nn


def test_base_flow_directions_are_abstract() -> None:
    f = flows.Flow()
    with pytest.raises(NotImplementedError):
        f.forward([[0.0]])
    with pytest.raises(NotImplementedError):
        f.inverse([[0.0]])


def test_as_tensor_passes_tensors_through() -> None:
    t = nn.Tensor(np.ones((1, 2)))
    assert flows.as_tensor(t) is t
    assert flows.as_tensor([[1, 2]]).data.dtype == np.float64


def test_flow_sequence_validates_layers() -> None:
    with pytest.raises(ValueError, match="at least one"):
        flows.FlowSequence([])
    with pytest.raises(ValueError, match="one dimension"):
        flows.FlowSequence([flows.Scaling(2), flows.Scaling(3)])


def test_flow_sequence_adds_log_dets_in_order() -> None:
    a, b = flows.Scaling(2), flows.Permute([1, 0])
    a.log_scale.data[...] = [0.5, -0.2]
    f = flows.FlowSequence([a, b])
    x = np.array([[1.0, 2.0]])
    assert np.allclose(f.forward(x).data, [[2.0 * math.exp(-0.2), math.exp(0.5)]])
    assert abs(f.log_det(x).item() - 0.3) < 1e-12


def test_standard_normal_log_prob_closed_form() -> None:
    z = np.array([[1.0, -2.0, 0.5]])
    expected = -0.5 * (z**2).sum() - 1.5 * math.log(2 * math.pi)
    assert abs(flows.standard_normal_log_prob(nn.Tensor(z)).item() - expected) < 1e-12


def test_log_prob_of_scaling_is_a_gaussian() -> None:
    f = flows.Scaling(1)
    f.log_scale.data[...] = [-math.log(2.0)]  # z = x / 2, so x ~ N(0, 4)
    x = np.array([[1.0]])
    expected = -0.5 * 0.25 - 0.5 * math.log(2 * math.pi * 4)
    assert abs(flows.log_prob(f, x).item() - expected) < 1e-12


def test_sample_is_seeded_and_accepts_generators() -> None:
    f = flows.AffineCoupling(2, rng=0)
    assert np.array_equal(flows.sample(f, 4, seed=1), flows.sample(f, 4, seed=1))
    gen = np.random.default_rng(1)
    assert np.array_equal(flows.sample(f, 4, seed=gen), flows.sample(f, 4, seed=1))


def test_result_dataclasses_are_frozen() -> None:
    r = flows.FitResult(losses=np.zeros(2), seconds=0.0)
    with pytest.raises(AttributeError):
        r.seconds = 1.0  # type: ignore[misc]
