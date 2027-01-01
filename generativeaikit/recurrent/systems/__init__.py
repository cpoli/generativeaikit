"""Models and algorithms for :mod:`generativeaikit.recurrent`."""

from generativeaikit.recurrent.systems.delta import *  # noqa: F403
from generativeaikit.recurrent.systems.delta import __all__ as _delta
from generativeaikit.recurrent.systems.gradient_flow import *  # noqa: F403
from generativeaikit.recurrent.systems.gradient_flow import __all__ as _gradient_flow
from generativeaikit.recurrent.systems.hopfield import *  # noqa: F403
from generativeaikit.recurrent.systems.hopfield import __all__ as _hopfield
from generativeaikit.recurrent.systems.linear_attention import *  # noqa: F403
from generativeaikit.recurrent.systems.linear_attention import __all__ as _linear_attention
from generativeaikit.recurrent.systems.mamba import *  # noqa: F403
from generativeaikit.recurrent.systems.mamba import __all__ as _mamba
from generativeaikit.recurrent.systems.recall import *  # noqa: F403
from generativeaikit.recurrent.systems.recall import __all__ as _recall
from generativeaikit.recurrent.systems.reservoir import *  # noqa: F403
from generativeaikit.recurrent.systems.reservoir import __all__ as _reservoir
from generativeaikit.recurrent.systems.retention import *  # noqa: F403
from generativeaikit.recurrent.systems.retention import __all__ as _retention
from generativeaikit.recurrent.systems.rnn import *  # noqa: F403
from generativeaikit.recurrent.systems.rnn import __all__ as _rnn
from generativeaikit.recurrent.systems.rwkv import *  # noqa: F403
from generativeaikit.recurrent.systems.rwkv import __all__ as _rwkv
from generativeaikit.recurrent.systems.ssd import *  # noqa: F403
from generativeaikit.recurrent.systems.ssd import __all__ as _ssd
from generativeaikit.recurrent.systems.ssm import *  # noqa: F403
from generativeaikit.recurrent.systems.ssm import __all__ as _ssm
from generativeaikit.recurrent.systems.through_time import *  # noqa: F403
from generativeaikit.recurrent.systems.through_time import __all__ as _through_time
from generativeaikit.recurrent.systems.titans import *  # noqa: F403
from generativeaikit.recurrent.systems.titans import __all__ as _titans

__all__: list[str] = [
    *_hopfield,
    *_rnn,
    *_through_time,
    *_gradient_flow,
    *_reservoir,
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
