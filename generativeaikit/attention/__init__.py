"""Attention and transformers: the variants that made the transformer what it is today.

Every self-attention layer here is a drop-in replacement for
:class:`generativeaikit.neural.CausalSelfAttention` (same constructor and call signature), so a
:class:`TransformerLM` can swap position schemes, sparse patterns and key-value
sharing one at a time. See ``docs/source/history/attention_breakthroughs.rst``.
"""

from __future__ import annotations

from generativeaikit.attention import core, systems
from generativeaikit.attention.core import *  # noqa: F403
from generativeaikit.attention.core.base import *  # noqa: F403
from generativeaikit.attention.systems import *  # noqa: F403

__all__ = sorted(set(core.__all__) | set(systems.__all__))
