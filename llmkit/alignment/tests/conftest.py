"""Shared tiny models: every unit test stays far below the 25k-parameter budget."""

import pytest

from llmkit import neural as nn
from llmkit.alignment import VOCAB

TINY = nn.GPTConfig(vocab=VOCAB, d_model=16, n_layers=1, n_heads=2, context=48)


@pytest.fixture
def tiny() -> nn.TinyGPT:
    return nn.TinyGPT.from_config(TINY, seed=0)
