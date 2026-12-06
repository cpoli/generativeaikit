"""Attention and transformers: the variants that made the transformer what it is today.

Every self-attention layer here is a drop-in replacement for
:class:`llmkit.neural.CausalSelfAttention` (same constructor and call signature), so a
:class:`TransformerLM` can swap position schemes, sparse patterns and key-value
sharing one at a time. See ``docs/source/history/attention_breakthroughs.rst``.
"""

from __future__ import annotations

from llmkit.attention import core, systems
from llmkit.attention.core import *  # noqa: F403
from llmkit.attention.core.base import *  # noqa: F403
from llmkit.attention.systems import *  # noqa: F403

__all__ = sorted(set(core.__all__) | set(systems.__all__))
