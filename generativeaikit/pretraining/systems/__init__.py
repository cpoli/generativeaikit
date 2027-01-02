"""Models and algorithms for :mod:`generativeaikit.pretraining`."""

from generativeaikit.pretraining.systems.averaging import *  # noqa: F403
from generativeaikit.pretraining.systems.averaging import __all__ as _averaging
from generativeaikit.pretraining.systems.collapse import *  # noqa: F403
from generativeaikit.pretraining.systems.collapse import __all__ as _collapse
from generativeaikit.pretraining.systems.doremi import *  # noqa: F403
from generativeaikit.pretraining.systems.doremi import __all__ as _doremi
from generativeaikit.pretraining.systems.fewshot import *  # noqa: F403
from generativeaikit.pretraining.systems.fewshot import __all__ as _fewshot
from generativeaikit.pretraining.systems.finetune import *  # noqa: F403
from generativeaikit.pretraining.systems.finetune import __all__ as _finetune
from generativeaikit.pretraining.systems.forgetting import *  # noqa: F403
from generativeaikit.pretraining.systems.forgetting import __all__ as _forgetting
from generativeaikit.pretraining.systems.greedy import *  # noqa: F403
from generativeaikit.pretraining.systems.greedy import __all__ as _greedy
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
from generativeaikit.pretraining.systems.parallel import *  # noqa: F403
from generativeaikit.pretraining.systems.parallel import __all__ as _parallel
from generativeaikit.pretraining.systems.permutation import *  # noqa: F403
from generativeaikit.pretraining.systems.permutation import __all__ as _permutation
from generativeaikit.pretraining.systems.precision import *  # noqa: F403
from generativeaikit.pretraining.systems.precision import __all__ as _precision
from generativeaikit.pretraining.systems.quality import *  # noqa: F403
from generativeaikit.pretraining.systems.quality import __all__ as _quality
from generativeaikit.pretraining.systems.schedules import *  # noqa: F403
from generativeaikit.pretraining.systems.schedules import __all__ as _schedules
from generativeaikit.pretraining.systems.synthetic import *  # noqa: F403
from generativeaikit.pretraining.systems.synthetic import __all__ as _synthetic

__all__: list[str] = [
    *_averaging,
    *_collapse,
    *_doremi,
    *_fewshot,
    *_finetune,
    *_forgetting,
    *_greedy,
    *_memorization,
    *_model,
    *_mup,
    *_objectives,
    *_optim,
    *_parallel,
    *_permutation,
    *_precision,
    *_quality,
    *_schedules,
    *_synthetic,
]
