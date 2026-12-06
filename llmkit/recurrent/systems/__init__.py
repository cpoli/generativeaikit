"""Models and algorithms for :mod:`llmkit.recurrent`."""

from llmkit.recurrent.systems.delta import *  # noqa: F403
from llmkit.recurrent.systems.delta import __all__ as _delta
from llmkit.recurrent.systems.gradient_flow import *  # noqa: F403
from llmkit.recurrent.systems.gradient_flow import __all__ as _gradient_flow
from llmkit.recurrent.systems.hopfield import *  # noqa: F403
from llmkit.recurrent.systems.hopfield import __all__ as _hopfield
from llmkit.recurrent.systems.linear_attention import *  # noqa: F403
from llmkit.recurrent.systems.linear_attention import __all__ as _linear_attention
from llmkit.recurrent.systems.mamba import *  # noqa: F403
from llmkit.recurrent.systems.mamba import __all__ as _mamba
from llmkit.recurrent.systems.recall import *  # noqa: F403
from llmkit.recurrent.systems.recall import __all__ as _recall
from llmkit.recurrent.systems.retention import *  # noqa: F403
from llmkit.recurrent.systems.retention import __all__ as _retention
from llmkit.recurrent.systems.rnn import *  # noqa: F403
from llmkit.recurrent.systems.rnn import __all__ as _rnn
from llmkit.recurrent.systems.rwkv import *  # noqa: F403
from llmkit.recurrent.systems.rwkv import __all__ as _rwkv
from llmkit.recurrent.systems.ssd import *  # noqa: F403
from llmkit.recurrent.systems.ssd import __all__ as _ssd
from llmkit.recurrent.systems.ssm import *  # noqa: F403
from llmkit.recurrent.systems.ssm import __all__ as _ssm
from llmkit.recurrent.systems.through_time import *  # noqa: F403
from llmkit.recurrent.systems.through_time import __all__ as _through_time
from llmkit.recurrent.systems.titans import *  # noqa: F403
from llmkit.recurrent.systems.titans import __all__ as _titans

__all__: list[str] = [
    *_hopfield,
    *_rnn,
    *_through_time,
    *_gradient_flow,
    *_linear_attention,
    *_delta,
    *_retention,
    *_rwkv,
    *_ssm,
    *_mamba,
    *_ssd,
    *_titans,
    *_recall,
]
