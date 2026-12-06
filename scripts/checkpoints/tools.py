"""Checkpoints for :mod:`generativeaikit.tools`: the base model of the Toolformer example.

Loaded by :func:`generativeaikit.tools.toolformer_base`. Weights are stored as float32 (PLAN.md
D7); training takes about 15 seconds on an M4.

Slugs
-----
``toolformer_base``
    A :class:`~generativeaikit.neural.TinyGPT` trained by
    :func:`~generativeaikit.tools.train_masked_lm` for 2000 steps on 4000 three-digit
    :func:`~generativeaikit.tools.addition_lines`, half with a random inline call.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import tools as tl


def build(seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Train the Toolformer base model."""
    del seed  # fixed seeds, so the example's numbers are stable
    lines = tl.addition_lines(4000, digits=3, seed=0)
    x, y = tl.encode_lines(tl.with_random_calls(lines, fraction=0.5, seed=1), 32)
    base = tl.train_masked_lm(
        x, y, len(tl.TOOL_CHARS), 2000, d_model=32, n_layers=2, n_heads=4, batch=32, seed=0
    )
    state = {k: np.asarray(v, dtype=np.float32) for k, v in base.state_dict().items()}
    return {"toolformer_base": state}
