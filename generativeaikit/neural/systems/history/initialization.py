"""Signal propagation at initialization: Glorot-Bengio, Saxe and He, measured on the engine."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.neural.core import ops
from generativeaikit.neural.core.tensor import Tensor
from generativeaikit.neural.systems.history.base import ActivationScales
from generativeaikit.neural.systems.init import xavier_normal
from generativeaikit.neural.systems.layers import Linear

__all__ = ["ACTIVATIONS", "activation_scales", "build_stack", "orthogonal"]

Array = npt.NDArray[np.float64]
Initializer = Callable[[tuple[int, ...], np.random.Generator], Array]


def _identity(x: Tensor) -> Tensor:
    return x


#: The hidden activations the depth experiments compare, by name.
ACTIVATIONS: dict[str, Callable[[Tensor], Tensor]] = {
    "linear": _identity,
    "relu": ops.relu,
    "sigmoid": ops.sigmoid,
    "tanh": ops.tanh,
}


def orthogonal(shape: Sequence[int], rng: np.random.Generator, gain: float = 1.0) -> Array:
    """A random (semi-)orthogonal matrix, the exact isometry of Saxe et al. (2014).

    The ``Q`` of a QR decomposition of a Gaussian matrix, with column signs fixed so the
    distribution is uniform (Haar). Usable as the ``init`` of
    :class:`~generativeaikit.neural.Linear`.

    Parameters
    ----------
    shape : tuple of int
        ``(rows, columns)``.
    rng : numpy.random.Generator
        Source of the random numbers.
    gain : float, default 1.0
        Factor on the matrix.

    Returns
    -------
    numpy.ndarray
        Weights of shape `shape`, in float64.

    References
    ----------
    A. M. Saxe, J. L. McClelland and S. Ganguli, "Exact solutions to the nonlinear
    dynamics of learning in deep linear neural networks", *ICLR*, 2014.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import orthogonal
    >>> q = orthogonal((4, 4), np.random.default_rng(0))
    >>> bool(np.allclose(q.T @ q, np.eye(4), rtol=1e-6, atol=1e-12))
    True
    """
    shape = tuple(shape)
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError(f"orthogonal needs a 2D shape, got {shape}")
    _validation.positive(gain, "gain")
    rows, cols = shape
    a = rng.normal(size=(max(rows, cols), min(rows, cols)))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))
    if rows < cols:
        q = q.T
    return np.asarray(gain * q, dtype=np.float64)


def _check_activation(activation: str) -> Callable[[Tensor], Tensor]:
    if activation not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")
    return ACTIVATIONS[activation]


def build_stack(
    depth: int, width: int, init: Initializer = xavier_normal, seed: int = DEFAULT_SEED
) -> list[Linear]:
    """``depth`` bias-free ``width x width`` engine layers drawn from one seeded generator.

    Parameters
    ----------
    depth : int
        Number of layers.
    width : int
        Inputs and outputs of each layer.
    init : callable, default xavier_normal
        Initializer, called as ``init(shape, rng)``.
    seed : int, optional
        Seed for the weights. Defaults to ``DEFAULT_SEED``.

    Returns
    -------
    list of Linear
        The layers, from input to output.

    Examples
    --------
    >>> from generativeaikit.neural.systems.history import build_stack
    >>> [layer.weight.shape for layer in build_stack(2, 3)]
    [(3, 3), (3, 3)]
    """
    _validation.integer(depth, "depth", minimum=1)
    _validation.integer(width, "width", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    return [Linear(width, width, bias=False, rng=rng, init=init) for _ in range(depth)]


def activation_scales(
    depth: int,
    width: int = 64,
    activation: str = "tanh",
    init: Initializer = xavier_normal,
    n: int = 256,
    seed: int = DEFAULT_SEED,
) -> ActivationScales:
    """Forward and backward signal sizes, layer by layer, in a fresh deep network.

    A batch of ``N(0, 1)`` inputs goes through ``depth`` layers ``h = act(h W)``; the
    loss ``sum(h_L * G) / sqrt(n)`` with a fixed Gaussian ``G`` makes the output
    gradient ``N(0, 1 / n)`` too, so the forward and backward numbers are comparable.
    Glorot and Bengio (2010) asked for both to stay constant with depth.

    Parameters
    ----------
    depth, width : int
    activation : str
        A key of :data:`ACTIVATIONS`.
    init : callable
        The weight initializer, for example :func:`~generativeaikit.neural.xavier_normal`,
        :func:`~generativeaikit.neural.he_normal` or :func:`orthogonal`.
    n : int
        Batch size.
    seed : int

    Returns
    -------
    ActivationScales

    Examples
    --------
    >>> from generativeaikit.neural.systems.history import activation_scales
    >>> s = activation_scales(5, width=16, activation="linear", n=64)
    >>> s.forward_rms.shape, s.backward_rms.shape
    ((5,), (5,))
    """
    act = _check_activation(activation)
    _validation.integer(n, "n", minimum=1)
    layers = build_stack(depth, width, init, seed)
    rng = np.random.default_rng(seed + 1)
    h = Tensor(rng.normal(size=(n, width)), requires_grad=True)
    inputs, outputs = [], []
    for layer in layers:
        h.retain_grad()
        inputs.append(h)
        h = act(layer(h))
        outputs.append(h)
    loss = (h * rng.normal(size=(n, width))).sum() / np.sqrt(n)
    loss.backward()
    forward = np.array([np.sqrt(np.mean(o.data**2)) for o in outputs])
    backward = np.array([np.sqrt(np.mean(i.grad**2)) for i in inputs])  # type: ignore[operator]
    return ActivationScales(forward, backward * np.sqrt(n))
