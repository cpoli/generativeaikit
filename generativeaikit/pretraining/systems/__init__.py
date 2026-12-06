"""Models and algorithms for :mod:`generativeaikit.pretraining`."""

from generativeaikit.pretraining.systems.doremi import *  # noqa: F403
from generativeaikit.pretraining.systems.doremi import __all__ as _doremi
from generativeaikit.pretraining.systems.finetune import *  # noqa: F403
from generativeaikit.pretraining.systems.finetune import __all__ as _finetune
from generativeaikit.pretraining.systems.memorization import *  # noqa: F403
from generativeaikit.pretraining.systems.memorization import __all__ as _memorization
from generativeaikit.pretraining.systems.model import *  # noqa: F403
from generativeaikit.pretraining.systems.model import __all__ as _model
from generativeaikit.pretraining.systems.mup import *  # noqa: F403
from generativeaikit.pretraining.systems.mup import __all__ as _mup
from generativeaikit.pretraining.systems.objectives import *  # noqa: F403
from generativeaikit.pretraining.systems.objectives import __all__ as _objectives
from generativeaikit.pretraining.systems.optim import *  # noqa: F403
from generativeaikit.pretraining.systems.optim import __all__ as _optim
from generativeaikit.pretraining.systems.precision import *  # noqa: F403
from generativeaikit.pretraining.systems.precision import __all__ as _precision
from generativeaikit.pretraining.systems.schedules import *  # noqa: F403
from generativeaikit.pretraining.systems.schedules import __all__ as _schedules

__all__: list[str] = [
    *_doremi,
    *_finetune,
    *_memorization,
    *_model,
    *_mup,
    *_objectives,
    *_optim,
    *_precision,
    *_schedules,
]
