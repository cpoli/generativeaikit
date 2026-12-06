"""Shared tiny models for the reasoning tests (D6: at most 25k parameters)."""

import pytest

from generativeaikit.reasoning.systems.lm import make_lm


@pytest.fixture
def tiny_lm():
    def build(context=24, seed=0):
        return make_lm(d_model=16, n_layers=1, n_heads=2, context=context, seed=seed)

    return build
