"""Historical mechanisms the engine does not ship, for the neural history gallery.

Small standalone NumPy implementations of the ideas on
:doc:`/history/neural_breakthroughs`: McCulloch-Pitts threshold logic, the perceptron
and LMS rules, forward-mode dual numbers, a constructive universal approximator,
signal-propagation and per-layer gradient measurements, batch normalization and
gradient checkpointing. Everything differentiable is built on :mod:`generativeaikit.neural`.
"""

from generativeaikit.neural.systems.history.base import (
    ActivationScales,
    CheckpointResult,
    ForwardGradient,
    LayerGradients,
    LMSResult,
    PerceptronResult,
    Staircase,
)
from generativeaikit.neural.systems.history.batchnorm import BatchNorm1d, batch_norm
from generativeaikit.neural.systems.history.checkpoint import (
    checkpointed_backward,
    segment_boundaries,
)
from generativeaikit.neural.systems.history.depth import layer_gradient_norms
from generativeaikit.neural.systems.history.forward_mode import (
    Dual,
    dual_exp,
    dual_log,
    dual_sin,
    dual_tanh,
    forward_gradient,
    jvp,
)
from generativeaikit.neural.systems.history.initialization import (
    ACTIVATIONS,
    activation_scales,
    build_stack,
    orthogonal,
)
from generativeaikit.neural.systems.history.perceptron import (
    least_squares,
    lms,
    novikoff_bound,
    perceptron,
    perceptron_predict,
)
from generativeaikit.neural.systems.history.threshold import (
    GATES,
    gate,
    threshold_unit,
    xor_network,
)
from generativeaikit.neural.systems.history.universal import staircase, sup_error

__all__ = [
    "ACTIVATIONS",
    "activation_scales",
    "ActivationScales",
    "batch_norm",
    "BatchNorm1d",
    "build_stack",
    "checkpointed_backward",
    "CheckpointResult",
    "Dual",
    "dual_exp",
    "dual_log",
    "dual_sin",
    "dual_tanh",
    "forward_gradient",
    "ForwardGradient",
    "GATES",
    "gate",
    "jvp",
    "layer_gradient_norms",
    "LayerGradients",
    "least_squares",
    "lms",
    "LMSResult",
    "novikoff_bound",
    "orthogonal",
    "perceptron",
    "perceptron_predict",
    "PerceptronResult",
    "segment_boundaries",
    "Staircase",
    "staircase",
    "sup_error",
    "threshold_unit",
    "xor_network",
]
