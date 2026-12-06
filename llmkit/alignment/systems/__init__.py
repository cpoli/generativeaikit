"""Models and algorithms for :mod:`llmkit.alignment`."""

from llmkit.alignment.systems import (
    constitutional,
    direct,
    instruction,
    offline,
    overoptimization,
    pipeline,
    policy_gradient,
    preferences,
    reward_model,
    rewards,
    rl,
    rollout,
    sycophancy,
)
from llmkit.alignment.systems.constitutional import *  # noqa: F403
from llmkit.alignment.systems.direct import *  # noqa: F403
from llmkit.alignment.systems.instruction import *  # noqa: F403
from llmkit.alignment.systems.offline import *  # noqa: F403
from llmkit.alignment.systems.overoptimization import *  # noqa: F403
from llmkit.alignment.systems.pipeline import *  # noqa: F403
from llmkit.alignment.systems.policy_gradient import *  # noqa: F403
from llmkit.alignment.systems.preferences import *  # noqa: F403
from llmkit.alignment.systems.reward_model import *  # noqa: F403
from llmkit.alignment.systems.rewards import *  # noqa: F403
from llmkit.alignment.systems.rl import *  # noqa: F403
from llmkit.alignment.systems.rollout import *  # noqa: F403
from llmkit.alignment.systems.sycophancy import *  # noqa: F403

__all__: list[str] = [
    *pipeline.__all__,
    *rollout.__all__,
    *rewards.__all__,
    *policy_gradient.__all__,
    *direct.__all__,
    *rl.__all__,
    *preferences.__all__,
    *reward_model.__all__,
    *offline.__all__,
    *overoptimization.__all__,
    *sycophancy.__all__,
    *constitutional.__all__,
    *instruction.__all__,
]
