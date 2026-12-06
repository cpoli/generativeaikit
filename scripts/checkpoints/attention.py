"""Checkpoints for :mod:`generativeaikit.attention`: a character model that grows an attention sink.

Slugs
-----
``sinks``
    A :class:`~generativeaikit.attention.TransformerLM` of
    :data:`~generativeaikit.attention.SINK_MODEL` (85k parameters) trained for
    :data:`~generativeaikit.attention.SINK_STEPS` steps of Adam (batch 32, learning rate 3e-3) on
    Shakespeare windows that start with a fixed start token, id ``vocab - 1``. Stored as float32
    (PLAN.md D7) and loaded as float64 by
    :func:`~generativeaikit.attention.sink_model`.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import attention as at
from generativeaikit import datasets
from generativeaikit import neural as nn


def build(seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Train the sink model."""
    text = datasets.shakespeare("train")
    tok = datasets.CharTokenizer.from_text(text + datasets.shakespeare("val"))
    start, T = tok.vocab_size, at.SINK_MODEL["context"]
    lm = at.TransformerLM(tok.vocab_size + 1, seed=seed, **at.SINK_MODEL)
    windows = datasets.batches(np.asarray(tok.encode(text)), T, 32, seed=seed)
    nn.train(
        lm,
        (at.with_start(b.x, start) for b in windows),
        lambda m, b: m.loss(*b),
        nn.Adam(lm.parameters(), lr=3e-3),
        steps=at.SINK_STEPS,
        seed=seed,
        log_every=10**9,
    )
    return {"sinks": {k: np.asarray(v, dtype=np.float32) for k, v in lm.state_dict().items()}}
