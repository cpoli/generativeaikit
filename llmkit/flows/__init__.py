"""Normalizing flows: invertible maps with tractable Jacobians, and their continuous limits.

From iterative Gaussianization (2000) through NICE, RealNVP, planar and autoregressive
flows (MADE, MAF, IAF), Glow's invertible linear layers, neural ODEs and FFJORD,
invertible residual networks and neural spline flows, to Boltzmann generators and the
regression-trained continuous flows: flow matching, rectified flow, stochastic
interpolants and minibatch optimal-transport couplings. Every model is a 2D density
from :mod:`llmkit.datasets`, trained on :mod:`llmkit.neural` in seconds.

>>> from llmkit import flows
>>> f = flows.AffineCoupling(2, rng=0)
>>> x = [[0.5, -1.0]]
>>> f.inverse(f.forward(x)).data.round(12).tolist()
[[0.5, -1.0]]
"""

from llmkit.flows.core import *  # noqa: F403
from llmkit.flows.core import __all__ as _core
from llmkit.flows.systems import *  # noqa: F403
from llmkit.flows.systems import __all__ as _systems
from llmkit.flows.utils import *  # noqa: F403
from llmkit.flows.utils import __all__ as _utils

__all__ = [*_core, *_systems, *_utils]
