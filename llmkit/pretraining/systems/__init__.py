"""Models and algorithms for :mod:`llmkit.pretraining`."""

from llmkit.pretraining.systems.doremi import *  # noqa: F403
from llmkit.pretraining.systems.doremi import __all__ as _doremi
from llmkit.pretraining.systems.finetune import *  # noqa: F403
from llmkit.pretraining.systems.finetune import __all__ as _finetune
from llmkit.pretraining.systems.memorization import *  # noqa: F403
from llmkit.pretraining.systems.memorization import __all__ as _memorization
from llmkit.pretraining.systems.model import *  # noqa: F403
from llmkit.pretraining.systems.model import __all__ as _model
from llmkit.pretraining.systems.mup import *  # noqa: F403
from llmkit.pretraining.systems.mup import __all__ as _mup
from llmkit.pretraining.systems.objectives import *  # noqa: F403
from llmkit.pretraining.systems.objectives import __all__ as _objectives
from llmkit.pretraining.systems.optim import *  # noqa: F403
from llmkit.pretraining.systems.optim import __all__ as _optim
from llmkit.pretraining.systems.precision import *  # noqa: F403
from llmkit.pretraining.systems.precision import __all__ as _precision
from llmkit.pretraining.systems.schedules import *  # noqa: F403
from llmkit.pretraining.systems.schedules import __all__ as _schedules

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
