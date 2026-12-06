"""Flows, solvers and training procedures of :mod:`generativeaikit.flows`."""

from generativeaikit.flows.systems.autoregressive import *  # noqa: F403
from generativeaikit.flows.systems.autoregressive import __all__ as _autoregressive
from generativeaikit.flows.systems.boltzmann import *  # noqa: F403
from generativeaikit.flows.systems.boltzmann import __all__ as _boltzmann
from generativeaikit.flows.systems.continuous import *  # noqa: F403
from generativeaikit.flows.systems.continuous import __all__ as _continuous
from generativeaikit.flows.systems.coupling import *  # noqa: F403
from generativeaikit.flows.systems.coupling import __all__ as _coupling
from generativeaikit.flows.systems.energies import *  # noqa: F403
from generativeaikit.flows.systems.energies import __all__ as _energies
from generativeaikit.flows.systems.gaussianization import *  # noqa: F403
from generativeaikit.flows.systems.gaussianization import __all__ as _gaussianization
from generativeaikit.flows.systems.glow import *  # noqa: F403
from generativeaikit.flows.systems.glow import __all__ as _glow
from generativeaikit.flows.systems.iresnet import *  # noqa: F403
from generativeaikit.flows.systems.iresnet import __all__ as _iresnet
from generativeaikit.flows.systems.matching import *  # noqa: F403
from generativeaikit.flows.systems.matching import __all__ as _matching
from generativeaikit.flows.systems.networks import *  # noqa: F403
from generativeaikit.flows.systems.networks import __all__ as _networks
from generativeaikit.flows.systems.planar import *  # noqa: F403
from generativeaikit.flows.systems.planar import __all__ as _planar
from generativeaikit.flows.systems.splines import *  # noqa: F403
from generativeaikit.flows.systems.splines import __all__ as _splines
from generativeaikit.flows.systems.training import *  # noqa: F403
from generativeaikit.flows.systems.training import __all__ as _training

__all__ = [
    *_autoregressive,
    *_boltzmann,
    *_continuous,
    *_coupling,
    *_energies,
    *_gaussianization,
    *_glow,
    *_iresnet,
    *_matching,
    *_networks,
    *_planar,
    *_splines,
    *_training,
]
