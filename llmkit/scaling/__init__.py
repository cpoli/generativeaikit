"""Scaling laws: power laws in parameters, data and compute, and the fits behind them.

The sweeps are of tiny :class:`~llmkit.neural.TinyGPT` models trained once in
``scripts/checkpoints/scaling.py``; their loss tables ship as checkpoints, and the examples
fit and plot from them.
"""

from llmkit.scaling.core import *  # noqa: F403
from llmkit.scaling.core import __all__ as _core
from llmkit.scaling.systems import *  # noqa: F403
from llmkit.scaling.systems import __all__ as _systems
from llmkit.scaling.utils import *  # noqa: F403
from llmkit.scaling.utils import __all__ as _utils

__all__: list[str] = [*_core, *_systems, *_utils]
