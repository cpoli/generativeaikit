"""Shared inputs: every model here is far below the 25k-parameter test budget."""

import numpy as np
import pytest

from generativeaikit import neural as nn


@pytest.fixture
def x() -> nn.Tensor:
    """A batch of two length-6 sequences of width 8."""
    return nn.Tensor(np.random.default_rng(0).normal(size=(2, 6, 8)))
