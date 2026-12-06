"""Helpers for :mod:`llmkit.attention`."""

from llmkit.attention.utils.heads import (
    Rng,
    as_generator,
    attend,
    attention_mask,
    merge_heads,
    mlp_width_for,
    probabilities,
    split_heads,
)

__all__ = [
    "Rng",
    "as_generator",
    "attend",
    "attention_mask",
    "merge_heads",
    "mlp_width_for",
    "probabilities",
    "split_heads",
]
