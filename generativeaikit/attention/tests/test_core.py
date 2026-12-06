import dataclasses

import numpy as np
import pytest

from generativeaikit.attention import PositionLoss, SaturationResult, SinkProfile


def test_position_loss_mean_ignores_unscored_positions_and_respects_the_range() -> None:
    r = PositionLoss(np.arange(1, 5), np.array([np.nan, 1.0, 2.0, 4.0]), np.zeros(4))
    assert abs(r.mean() - 7 / 3) < 1e-10
    assert abs(r.mean(3) - 3.0) < 1e-10
    assert abs(r.mean(2, 4) - 1.5) < 1e-10


def test_results_are_frozen() -> None:
    s = SinkProfile(np.zeros((1, 2)), 0.5)
    r = SaturationResult(np.array([1]), np.ones(1), np.ones(1), np.ones(1), True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.uniform = 1.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.scaled = False  # type: ignore[misc]
