"""Helpers of :mod:`generativeaikit.efficiency`: module surgery and the Shakespeare LM setting."""

from generativeaikit.efficiency.utils.lm import *  # noqa: F403
from generativeaikit.efficiency.utils.lm import __all__ as _lm
from generativeaikit.efficiency.utils.modules import *  # noqa: F403
from generativeaikit.efficiency.utils.modules import __all__ as _modules

__all__ = [*_lm, *_modules]
