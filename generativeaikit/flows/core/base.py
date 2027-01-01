"""The flow interface and the frozen result dataclasses shared by :mod:`generativeaikit.flows`.

Convention: a flow's :meth:`~Flow.forward` maps data ``x`` to the base variable ``z``
(the *normalizing* direction), :meth:`~Flow.inverse` maps ``z`` back to ``x`` (the
*sampling* direction), and :meth:`~Flow.log_det` is ``log |det dz/dx|`` per sample.
The change of variables then gives ``log p(x) = log N(z; 0, I) + log_det(x)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn

__all__ = [
    "BoltzmannResult",
    "FitResult",
    "Flow",
    "FlowSequence",
    "GaussianizationResult",
    "MatchingResult",
    "StepsReport",
    "as_tensor",
    "log_prob",
    "sample",
    "standard_normal_log_prob",
]

Array = npt.NDArray[np.float64]

_LOG_2PI = float(np.log(2 * np.pi))


def as_tensor(x: nn.Tensor | npt.ArrayLike) -> nn.Tensor:
    """Wrap an array as a constant :class:`~generativeaikit.neural.Tensor`; pass tensors through.

    Parameters
    ----------
    x : array_like or Tensor
        The values to wrap.

    Returns
    -------
    Tensor
        ``x`` itself if it is a tensor, otherwise a float64 tensor of the same shape that
        records no gradient.

    Examples
    --------
    >>> as_tensor([[1.0, 2.0]]).shape
    (1, 2)
    """
    return x if isinstance(x, nn.Tensor) else nn.Tensor(np.asarray(x, dtype=np.float64))


class Flow(nn.Module):
    """An invertible map with a tractable Jacobian determinant.

    Subclasses implement :meth:`forward_and_log_det` and :meth:`inverse_and_log_det`;
    :meth:`forward`, :meth:`inverse` and :meth:`log_det` are derived from them. A
    direction that has no closed form (the inverse of a planar or residual flow, the
    forward pass of an inverse autoregressive flow) is solved numerically.

    Attributes
    ----------
    dim : int
        The dimension of ``x`` and ``z``.
    """

    dim: int

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Map data to the base variable and return the log-determinant of the map.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` values of ``log |det dz/dx|``, in nats.
        """
        raise NotImplementedError

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Map the base variable to data and return the log-determinant of that map.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` values of ``log |det dx/dz|``, in nats: minus the log-determinant of the
            forward map at the same point.
        """
        raise NotImplementedError

    def forward(self, x: nn.Tensor | npt.ArrayLike) -> nn.Tensor:
        """Map data to the base variable, the normalizing direction.

        Parameters
        ----------
        x : array_like or Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        Tensor
            ``(n, d)`` base points ``z = f(x)``.
        """
        return self.forward_and_log_det(as_tensor(x))[0]

    def inverse(self, z: nn.Tensor | npt.ArrayLike) -> nn.Tensor:
        """Map the base variable to data, the sampling direction.

        Parameters
        ----------
        z : array_like or Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        Tensor
            ``(n, d)`` data points ``x = f^{-1}(z)``.
        """
        return self.inverse_and_log_det(as_tensor(z))[0]

    def log_det(self, x: nn.Tensor | npt.ArrayLike) -> nn.Tensor:
        """The log-determinant ``log |det dz/dx|`` of the forward map at each row of ``x``.

        Parameters
        ----------
        x : array_like or Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        Tensor
            ``(n,)`` log-determinants, in nats.
        """
        return self.forward_and_log_det(as_tensor(x))[1]


class FlowSequence(Flow):
    """Compose flows: ``forward`` applies them in order, ``inverse`` in reverse.

    Parameters
    ----------
    layers : sequence of Flow
        The layers, all of the same dimension.

    Raises
    ------
    ValueError
        No layers, or layers of different dimensions.

    Examples
    --------
    >>> from generativeaikit import flows
    >>> f = FlowSequence([flows.AffineCoupling(2, rng=0), flows.Permute([1, 0])])
    >>> x = np.random.default_rng(0).normal(size=(4, 2))
    >>> bool(np.allclose(f.inverse(f.forward(x)).data, x))
    True
    """

    def __init__(self, layers: Sequence[Flow]) -> None:
        super().__init__()
        if not layers:
            raise ValueError("a FlowSequence needs at least one layer")
        dims = {layer.dim for layer in layers}
        if len(dims) != 1:
            raise ValueError(f"all layers must share one dimension, not {sorted(dims)}")
        self.layers = list(layers)
        self.dim = dims.pop()

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Apply the layers in order and add up their log-determinants.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` sums of the layers' ``log |det|``, in nats.
        """
        total: nn.Tensor | None = None
        for layer in self.layers:
            x, ld = layer.forward_and_log_det(x)
            total = ld if total is None else total + ld
        assert total is not None
        return x, total

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Invert the layers, last one first, and add up their log-determinants.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` sums of the inverse layers' ``log |det|``, in nats.
        """
        total: nn.Tensor | None = None
        for layer in reversed(self.layers):
            z, ld = layer.inverse_and_log_det(z)
            total = ld if total is None else total + ld
        assert total is not None
        return z, total


def standard_normal_log_prob(z: nn.Tensor) -> nn.Tensor:
    """``log N(z; 0, I)`` summed over the last axis.

    Parameters
    ----------
    z : Tensor
        ``(..., d)`` points.

    Returns
    -------
    Tensor
        Log-densities of shape ``(...)``, in nats.

    Examples
    --------
    >>> round(float(standard_normal_log_prob(as_tensor([[0.0, 0.0]])).data[0]), 6)
    -1.837877
    """
    d = z.shape[-1]
    return (z * z).sum(axis=-1) * -0.5 - 0.5 * d * _LOG_2PI


def log_prob(flow: Flow, x: nn.Tensor | npt.ArrayLike) -> nn.Tensor:
    """The exact log-density ``log N(f(x); 0, I) + log |det df/dx|`` of each row.

    Parameters
    ----------
    flow : Flow
        The model; only its forward direction is used.
    x : array_like or Tensor
        ``(n, d)`` data points, one per row.

    Returns
    -------
    Tensor
        ``(n,)`` log-densities in nats, differentiable in the flow's parameters when its
        forward direction is.

    Examples
    --------
    >>> from generativeaikit import flows
    >>> f = flows.AffineCoupling(2, rng=0)
    >>> log_prob(f, np.zeros((3, 2))).shape
    (3,)
    """
    z, ld = flow.forward_and_log_det(as_tensor(x))
    return standard_normal_log_prob(z) + ld


def sample(flow: Flow, n: int, seed: int | np.random.Generator = 0) -> Array:
    """Draw ``n`` samples by pushing standard normal noise through ``flow.inverse``.

    Parameters
    ----------
    flow : Flow
        The model; only its inverse direction is used.
    n : int
        Number of samples.
    seed : int or Generator
        Noise seed, or a generator to draw the noise from.

    Returns
    -------
    numpy.ndarray
        ``(n, d)`` samples, without gradients.

    Examples
    --------
    >>> from generativeaikit import flows
    >>> sample(flows.AffineCoupling(2, rng=0), 5).shape
    (5, 2)
    """
    gen = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    with nn.no_grad():
        return np.asarray(flow.inverse(gen.normal(size=(n, flow.dim))).data)


@dataclass(frozen=True)
class FitResult:
    """The loss curve of a training run.

    Attributes
    ----------
    losses : ndarray
        The minibatch loss at each step (negative log-likelihood in nats per sample,
        or the reverse-KL objective for variational fits).
    seconds : float
        Wall-clock training time.
    """

    losses: Array
    seconds: float


@dataclass(frozen=True)
class GaussianizationResult:
    """Iterative Gaussianization of a sample.

    Attributes
    ----------
    flow : FlowSequence
        One rotation and marginal Gaussianization per iteration.
    nll : ndarray
        Mean negative log-likelihood of the fitted density after each iteration.
    gaussianity : ndarray
        Mean absolute excess kurtosis plus mean absolute skewness of the transformed
        sample after each iteration; zero for a Gaussian.
    """

    flow: FlowSequence
    nll: Array
    gaussianity: Array


@dataclass(frozen=True)
class MatchingResult:
    """A velocity field trained by regression on an interpolant.

    Attributes
    ----------
    losses : ndarray
        The regression loss at each step.
    seconds : float
        Wall-clock training time.
    method : str
        The interpolant or coupling that produced the targets.
    """

    losses: Array
    seconds: float
    method: str


@dataclass(frozen=True)
class StepsReport:
    """How straight a learned flow is and how many solver steps it needs.

    Attributes
    ----------
    straightness : float
        ``E int_0^1 ||(x_1 - x_0) - v(x_t, t)||^2 dt`` along fine ODE trajectories
        (Liu et al. 2022); zero for straight paths.
    steps : ndarray
        Euler step counts.
    error : ndarray
        Mean distance between the Euler endpoint with that many steps and a fine RK4
        endpoint from the same noise.
    """

    straightness: float
    steps: npt.NDArray[np.int64]
    error: Array


@dataclass(frozen=True)
class BoltzmannResult:
    """Importance-reweighted samples from a Boltzmann generator.

    Attributes
    ----------
    samples : ndarray
        ``(n, 2)`` generated configurations.
    log_weights : ndarray
        ``-u(x) - log q(x)``, unnormalized.
    ess : float
        Kish effective sample size as a fraction of ``n``.
    free_energy : float
        Reweighted estimate of ``F_right - F_left = -log(Z_right / Z_left)`` in units
        of ``kT``.
    right_fraction : float
        Fraction of raw (unweighted) samples with ``x_1 > 0``.
    """

    samples: Array
    log_weights: Array
    ess: float
    free_energy: float
    right_fraction: float
