"""Shared tiny models: every unit test stays far below the 25k-parameter budget."""

import pytest

from generativeaikit.interpretability import HookedTransformer


@pytest.fixture
def attn_only() -> HookedTransformer:
    """Two attention-only layers, two heads: 1.7k parameters."""
    return HookedTransformer(7, 8, 2, 2, 8, seed=0, mlp=False, norm=False)


@pytest.fixture
def full() -> HookedTransformer:
    """Two layers with norms and MLPs: about 2k parameters."""
    return HookedTransformer(7, 8, 2, 2, 8, seed=1)
