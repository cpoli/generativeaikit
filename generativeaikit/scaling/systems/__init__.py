"""Scaling-law fits, learning curves and the tiny-model sweeps they are fitted to."""

from generativeaikit.scaling.systems import (
    allocation,
    batch_size,
    broken,
    double_descent,
    emergence,
    explained,
    extrapolation,
    fitting,
    grokking,
    learning_curves,
    manifold,
    precision,
    pruning,
    quanta,
    routing,
    test_time,
    training,
)
from generativeaikit.scaling.systems.allocation import *  # noqa: F403
from generativeaikit.scaling.systems.batch_size import *  # noqa: F403
from generativeaikit.scaling.systems.broken import *  # noqa: F403
from generativeaikit.scaling.systems.double_descent import *  # noqa: F403
from generativeaikit.scaling.systems.emergence import *  # noqa: F403
from generativeaikit.scaling.systems.explained import *  # noqa: F403
from generativeaikit.scaling.systems.extrapolation import *  # noqa: F403
from generativeaikit.scaling.systems.fitting import *  # noqa: F403
from generativeaikit.scaling.systems.grokking import *  # noqa: F403
from generativeaikit.scaling.systems.learning_curves import *  # noqa: F403
from generativeaikit.scaling.systems.manifold import *  # noqa: F403
from generativeaikit.scaling.systems.precision import *  # noqa: F403
from generativeaikit.scaling.systems.pruning import *  # noqa: F403
from generativeaikit.scaling.systems.quanta import *  # noqa: F403
from generativeaikit.scaling.systems.routing import *  # noqa: F403
from generativeaikit.scaling.systems.test_time import *  # noqa: F403
from generativeaikit.scaling.systems.training import *  # noqa: F403

__all__: list[str] = [
    *fitting.__all__,
    *learning_curves.__all__,
    *double_descent.__all__,
    *manifold.__all__,
    *training.__all__,
    *allocation.__all__,
    *emergence.__all__,
    *test_time.__all__,
    *grokking.__all__,
    *explained.__all__,
    *extrapolation.__all__,
    *pruning.__all__,
    *quanta.__all__,
    *batch_size.__all__,
    *routing.__all__,
    *precision.__all__,
    *broken.__all__,
]
