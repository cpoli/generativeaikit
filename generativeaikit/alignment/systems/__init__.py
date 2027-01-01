"""Models and algorithms for :mod:`generativeaikit.alignment`."""

from generativeaikit.alignment.systems import (
    constitutional,
    direct,
    instruction,
    offline,
    overoptimization,
    pipeline,
    policy_gradient,
    preferences,
    ranked,
    red_teaming,
    refusal,
    reward_model,
    rewards,
    rl,
    rollout,
    sleeper,
    sycophancy,
    trust_region,
    weak_to_strong,
)
from generativeaikit.alignment.systems.constitutional import *  # noqa: F403
from generativeaikit.alignment.systems.direct import *  # noqa: F403
from generativeaikit.alignment.systems.instruction import *  # noqa: F403
from generativeaikit.alignment.systems.offline import *  # noqa: F403
from generativeaikit.alignment.systems.overoptimization import *  # noqa: F403
from generativeaikit.alignment.systems.pipeline import *  # noqa: F403
from generativeaikit.alignment.systems.policy_gradient import *  # noqa: F403
from generativeaikit.alignment.systems.preferences import *  # noqa: F403
from generativeaikit.alignment.systems.ranked import *  # noqa: F403
from generativeaikit.alignment.systems.red_teaming import *  # noqa: F403
from generativeaikit.alignment.systems.refusal import *  # noqa: F403
from generativeaikit.alignment.systems.reward_model import *  # noqa: F403
from generativeaikit.alignment.systems.rewards import *  # noqa: F403
from generativeaikit.alignment.systems.rl import *  # noqa: F403
from generativeaikit.alignment.systems.rollout import *  # noqa: F403
from generativeaikit.alignment.systems.sleeper import *  # noqa: F403
from generativeaikit.alignment.systems.sycophancy import *  # noqa: F403
from generativeaikit.alignment.systems.trust_region import *  # noqa: F403
from generativeaikit.alignment.systems.weak_to_strong import *  # noqa: F403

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
    *ranked.__all__,
    *red_teaming.__all__,
    *refusal.__all__,
    *sleeper.__all__,
    *trust_region.__all__,
    *weak_to_strong.__all__,
]
