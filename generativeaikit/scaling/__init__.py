"""Scaling laws: power laws in parameters, data and compute, and the fits behind them.

The sweeps are of tiny :class:`~generativeaikit.neural.TinyGPT` models trained once in
``scripts/checkpoints/scaling.py``; their loss tables ship as checkpoints, and the examples
fit and plot from them.
"""

from generativeaikit.scaling.core import *  # noqa: F403
from generativeaikit.scaling.core import __all__ as _core
from generativeaikit.scaling.systems import *  # noqa: F403
from generativeaikit.scaling.systems import __all__ as _systems
from generativeaikit.scaling.utils import *  # noqa: F403
from generativeaikit.scaling.utils import __all__ as _utils

__all__: list[str] = [*_core, *_systems, *_utils]
