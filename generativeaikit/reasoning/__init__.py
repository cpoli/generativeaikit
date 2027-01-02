"""Reasoning: in-context learning, chains of thought, verifiers and search at test time.

Tiny character-level transformers learn multi-digit addition with and without a
scratchpad, and the experiments ask what the intermediate steps buy: prompting with
exemplars or a trigger, sampling and voting, verifiers on outcomes and on steps,
self-taught rationales, continuous thoughts, budgets on thinking, and whether the
written steps are what decides the answer. Linear-regression prompts show in-context
learning as an algorithm, and smaller tasks test random labels, irrelevant clauses,
reversed facts, filler tokens and a monitored chain of thought. UCT and tree
of thoughts search a game and the game of 24.
The larger models ship as checkpoints made by ``scripts/checkpoints/reasoning.py``.
"""

from generativeaikit.reasoning.core import *  # noqa: F403
from generativeaikit.reasoning.core import __all__ as _core
from generativeaikit.reasoning.systems import *  # noqa: F403
from generativeaikit.reasoning.systems import __all__ as _systems
from generativeaikit.reasoning.utils import *  # noqa: F403
from generativeaikit.reasoning.utils import __all__ as _utils

__all__: list[str] = [*_core, *_systems, *_utils]
