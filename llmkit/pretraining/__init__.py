"""Pretraining: objectives, schedules, precision, scaling rules and data for small LMs.

Every objective (causal LM, masked LM, span corruption, ELECTRA, fill-in-the-middle,
multi-token prediction) is a data collator plus a loss over one shared
:class:`TinyTransformer`, so they can be compared at equal compute. See
``docs/source/history/pretraining_breakthroughs.rst``.
"""

from llmkit.pretraining import core, systems
from llmkit.pretraining.core import *  # noqa: F403
from llmkit.pretraining.systems import *  # noqa: F403

__all__ = [*core.__all__, *systems.__all__]
