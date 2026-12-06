"""Scaling-law fits, learning curves and the tiny-model sweeps they are fitted to."""

from llmkit.scaling.systems import (
    allocation,
    double_descent,
    emergence,
    fitting,
    grokking,
    learning_curves,
    manifold,
    test_time,
    training,
)
from llmkit.scaling.systems.allocation import *  # noqa: F403
from llmkit.scaling.systems.double_descent import *  # noqa: F403
from llmkit.scaling.systems.emergence import *  # noqa: F403
from llmkit.scaling.systems.fitting import *  # noqa: F403
from llmkit.scaling.systems.grokking import *  # noqa: F403
from llmkit.scaling.systems.learning_curves import *  # noqa: F403
from llmkit.scaling.systems.manifold import *  # noqa: F403
from llmkit.scaling.systems.test_time import *  # noqa: F403
from llmkit.scaling.systems.training import *  # noqa: F403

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
]
