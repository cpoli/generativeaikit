"""Alignment: from a base model to a policy shaped by preferences and rewards.

One fixed pipeline on three-digit addition: a pretrained
:class:`~llmkit.neural.TinyGPT` base, supervised fine-tuning, a reward model or
preferences from a simulated human whose hidden reward is known exactly, then a policy
update (PPO, DPO, IPO, KTO, GRPO, RLVR or self-distilled RLVR).
"""

from llmkit.alignment.core import *  # noqa: F403
from llmkit.alignment.core import __all__ as _core
from llmkit.alignment.systems import *  # noqa: F403
from llmkit.alignment.systems import __all__ as _systems
from llmkit.alignment.utils import *  # noqa: F403
from llmkit.alignment.utils import __all__ as _utils

__all__: list[str] = [*_core, *_systems, *_utils]
"""Preference models, policy optimizers and the addition world they are tested on."""
