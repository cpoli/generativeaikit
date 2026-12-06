"""Helpers of :mod:`llmkit.efficiency`: module surgery and the Shakespeare LM setting."""

from llmkit.efficiency.utils.lm import *  # noqa: F403
from llmkit.efficiency.utils.lm import __all__ as _lm
from llmkit.efficiency.utils.modules import *  # noqa: F403
from llmkit.efficiency.utils.modules import __all__ as _modules

__all__ = [*_lm, *_modules]
