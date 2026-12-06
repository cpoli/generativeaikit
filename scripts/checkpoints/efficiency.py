"""Checkpoints for :mod:`generativeaikit.efficiency`: the model that every experiment compresses.

Slugs
-----
``gpt``
    :data:`~generativeaikit.neural.TINY_25K` trained for
    :data:`~generativeaikit.efficiency.GPT_STEPS` steps of
    :func:`~generativeaikit.efficiency.train_lm` (batch 32, AdamW, peak learning rate 3e-3 with
    cosine decay) on the Shakespeare training split. Stored as float32 (PLAN.md D7) and loaded as
    float64 by :func:`~generativeaikit.efficiency.load_gpt`.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn


def build(seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Train the bundled Shakespeare model."""
    model = nn.TinyGPT.from_config(nn.TINY_25K, seed=seed)
    ef.train_lm(model, ef.corpus("train"), ef.GPT_STEPS, batch=32, lr=3e-3, seed=seed)
    return {"gpt": {k: np.asarray(v, dtype=np.float32) for k, v in model.state_dict().items()}}
