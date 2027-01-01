"""Equivariant flows for particle systems (Koehler, Klein and Noe 2020).

The energy of a set of identical particles does not change when the set is rotated,
reflected or relabelled. If the base density is invariant under a symmetry and the map
commutes with it, the model density is invariant too, exactly and before any training. Here
the map is a continuous flow whose field moves each particle along its directions to the
others,

``v_i = sum_{j != i} phi(|x_i - x_j|, t) (x_i - x_j)``,

with ``phi`` a sum of Gaussian bumps in the distance. Its divergence is a sum over pairs,
``sum_{i != j} [D phi(d) + d phi'(d)]``, with no Jacobian to form.

The pairwise forces cancel, so the centre of mass never moves. A translation-invariant
density on all of space cannot be normalized, so densities are taken on configurations with
the centre of mass at the origin, a space of dimension ``(N - 1) D``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.flows.core.base import Flow, as_tensor, standard_normal_log_prob
from generativeaikit.flows.systems.continuous import State, rk4

__all__ = [
    "EquivariantFlow",
    "RadialField",
    "centred_log_prob",
    "mean_free_basis",
    "particle_energy",
    "sample_particles",
]

Array = npt.NDArray[np.float64]


def _pairs(n: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    i, j = np.triu_indices(n, 1)
    return i, j


def particle_energy(
    x: npt.ArrayLike,
    space: int = 2,
    a: float = 0.0,
    b: float = -4.0,
    c: float = 0.9,
    d0: float = 4.0,
) -> Array:
    """The energy ``sum_{i<j} a r + b r^2 + c r^4`` with ``r = |x_i - x_j| - d0``.

    With ``b < 0 < c`` each pair prefers one of two distances. The defaults, with four
    particles in the plane, are the paper's DW4 system.

    Parameters
    ----------
    x : array_like
        ``(n, N D)`` configurations, one per row, particle after particle.
    space : int
        Dimension ``D`` of the space the particles live in.
    a, b, c : float
        Coefficients of the linear, quadratic and quartic terms.
    d0 : float
        The distance at which the double well is centred.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` energies, in units of ``kT``.

    Examples
    --------
    >>> particle_energy([[0.0, 0.0, 5.0, 0.0]]).round(6).tolist()  # r = 1
    [-3.1]
    """
    X = np.asarray(x, dtype=np.float64)
    X = X.reshape(len(X), -1, space)
    i, j = _pairs(X.shape[1])
    r = np.linalg.norm(X[:, i] - X[:, j], axis=-1) - d0
    return np.asarray((a * r + b * r**2 + c * r**4).sum(axis=1))


def sample_particles(
    n: int,
    particles: int = 4,
    space: int = 2,
    steps: int = 2000,
    step_size: float = 0.4,
    seed: int = 0,
) -> Array:
    """Draw configurations from ``exp(-particle_energy(x))`` by Metropolis sampling.

    Runs ``n`` independent chains from Gaussian starts and keeps the last state of each, with
    its centre of mass moved to the origin.

    Parameters
    ----------
    n : int
        Number of configurations, one chain each.
    particles, space : int
        Number of particles ``N`` and dimension ``D`` of their space.
    steps : int
        Metropolis steps per chain.
    step_size : float
        Standard deviation of the proposed move of every coordinate.
    seed : int
        Random seed.

    Returns
    -------
    numpy.ndarray
        ``(n, N D)`` centred configurations.

    Examples
    --------
    >>> x = sample_particles(10, steps=50)
    >>> x.shape, bool(np.allclose(x.reshape(10, 4, 2).mean(axis=1), 0, atol=1e-12))
    ((10, 8), True)
    """
    gen = np.random.default_rng(seed)
    x = gen.normal(size=(n, particles * space)) * 2
    u = particle_energy(x, space)
    for _ in range(steps):
        y = x + gen.normal(size=x.shape) * step_size
        uy = particle_energy(y, space)
        accept = np.log(gen.uniform(size=n)) < u - uy
        x[accept], u[accept] = y[accept], uy[accept]
    X = x.reshape(n, particles, space)
    return np.asarray((X - X.mean(axis=1, keepdims=True)).reshape(n, -1))


def mean_free_basis(particles: int, space: int = 2) -> Array:
    """An orthonormal basis of the configurations whose centre of mass is the origin.

    Multiplying centred configurations by it gives coordinates in which a flow without the
    symmetry, such as a :class:`~generativeaikit.flows.systems.continuous.CNF`, has densities
    comparable with :func:`centred_log_prob`.

    Parameters
    ----------
    particles, space : int
        Number of particles ``N`` and dimension ``D`` of their space.

    Returns
    -------
    numpy.ndarray
        ``(N D, (N - 1) D)`` matrix with orthonormal columns.

    Examples
    --------
    >>> B = mean_free_basis(3)
    >>> B.shape, bool(np.allclose(B.T @ B, np.eye(4)))
    ((6, 4), True)
    """
    helmert = np.zeros((particles, particles - 1))
    for k in range(1, particles):
        helmert[:k, k - 1] = 1.0
        helmert[k, k - 1] = -k
        helmert[:, k - 1] /= np.sqrt(k * (k + 1))
    return np.asarray(np.kron(helmert, np.eye(space)), dtype=np.float64)


class RadialField(nn.Module):
    """Pairwise forces along the lines between particles, with a learned profile.

    ``phi(d, t) = sum_{k,l} W_kl exp(-(d - c_k)^2 / 2 s^2) T_l(t)``, with fixed centres
    ``c_k`` and time bumps ``T_l``, normalized to sum to one. ``W`` is the only parameter and
    starts at zero, where the flow is the identity.

    Parameters
    ----------
    particles, space : int
        Number of particles ``N`` and dimension ``D`` of their space.
    centres : int
        Number of Gaussian bumps in the distance, at least 2.
    times : int
        Number of Gaussian bumps in time, at least 2.
    reach : float
        The centres are equally spaced on ``[0, reach]``, with their spacing as width.

    Examples
    --------
    >>> RadialField(4).num_parameters()
    100
    """

    def __init__(
        self,
        particles: int,
        space: int = 2,
        centres: int = 20,
        times: int = 5,
        reach: float = 8.0,
    ) -> None:
        super().__init__()
        self.particles, self.space = particles, space
        self.centres, self.width = np.linspace(0, reach, centres), reach / (centres - 1)
        self.times = np.linspace(0, 1, times)
        self.weight = nn.Tensor(np.zeros((centres, times)), requires_grad=True)
        i, j = _pairs(particles)
        self._i, self._j = i, j
        # incidence matrix: +1 for the first particle of each pair, -1 for the second
        self._incidence = np.zeros((len(i), particles))
        self._incidence[np.arange(len(i)), i] = 1.0
        self._incidence[np.arange(len(i)), j] = -1.0

    def velocity_and_divergence(self, x: nn.Tensor, t: float) -> tuple[nn.Tensor, nn.Tensor]:
        """The velocity of every particle and the divergence of the whole field.

        Parameters
        ----------
        x : Tensor
            ``(n, N D)`` configurations.
        t : float
            Time.

        Returns
        -------
        v : Tensor
            ``(n, N D)`` velocities, which sum to zero over the particles.
        divergence : Tensor
            ``(n,)`` traces of the Jacobian.
        """
        n = x.shape[0]
        X = nn.reshape(x, (n, self.particles, self.space))
        diff = nn.getitem(X, (slice(None), self._i)) - nn.getitem(X, (slice(None), self._j))
        d = ((diff * diff).sum(axis=-1, keepdims=True) + 1e-12) ** 0.5  # (n, pairs, 1)
        bumps = np.exp(-0.5 * ((t - self.times) * (len(self.times) - 1)) ** 2)
        w = self.weight @ nn.Tensor(bumps[:, None] / bumps.sum())  # (centres, 1)
        r = (d - self.centres) / self.width
        g = nn.exp(r * r * -0.5)
        phi = g @ w
        slope = (g * r * (-1.0 / self.width)) @ w
        v = nn.Tensor(self._incidence.T) @ (phi * diff)
        # each unordered pair is counted from both ends
        div = (phi * float(self.space) + d * slope).sum(axis=(1, 2)) * 2.0
        return nn.reshape(v, x.shape), div


class EquivariantFlow(Flow):
    """A continuous flow driven by a :class:`RadialField`, base at ``t = 0``, data at ``t = 1``.

    It commutes with rotations, reflections and translations of the configuration and with
    relabelling of the particles. Use :func:`centred_log_prob` for densities.

    Parameters
    ----------
    particles, space : int
        Number of particles ``N`` and dimension ``D`` of their space.
    steps : int
        RK4 steps over ``[0, 1]``.
    centres, times : int
        Gaussian bumps of the field in distance and in time.
    reach : float
        Largest distance covered by the bumps.

    References
    ----------
    Koehler, J., Klein, L. and Noe, F. (2020). Equivariant flows: exact likelihood
    generative learning for symmetric densities. ICML, PMLR 119, 5361-5370.

    Examples
    --------
    >>> f = EquivariantFlow(4)
    >>> f.field.weight.data[...] = np.random.default_rng(0).normal(size=(20, 5)) * 0.1
    >>> x = np.random.default_rng(1).normal(size=(3, 8))
    >>> turned = (x.reshape(3, 4, 2) @ np.array([[0.0, 1.0], [-1.0, 0.0]])).reshape(3, 8)
    >>> bool(np.allclose(f.log_det(turned).data, f.log_det(x).data))
    True
    """

    def __init__(
        self,
        particles: int,
        space: int = 2,
        steps: int = 10,
        centres: int = 20,
        times: int = 5,
        reach: float = 8.0,
    ) -> None:
        super().__init__()
        self.dim, self.steps = particles * space, steps
        self.field = RadialField(particles, space, centres, times, reach)

    def _solve(self, x: nn.Tensor, t0: float, t1: float) -> tuple[nn.Tensor, nn.Tensor]:
        def rhs(state: State, t: float) -> State:
            return self.field.velocity_and_divergence(state[0], t)

        y, ell = rk4(rhs, (x, nn.Tensor(np.zeros(x.shape[0]))), t0, t1, self.steps)
        return y, ell

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Integrate from data at ``t = 1`` back to the base at ``t = 0``.

        Parameters
        ----------
        x : Tensor
            ``(n, N D)`` configurations, one per row.

        Returns
        -------
        z : Tensor
            ``(n, N D)`` base configurations with the same centres of mass.
        log_det : Tensor
            ``(n,)`` values of ``-int_0^1 div v dt``, in nats.
        """
        return self._solve(x, 1.0, 0.0)

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Integrate from the base at ``t = 0`` to data at ``t = 1``.

        Parameters
        ----------
        z : Tensor
            ``(n, N D)`` base configurations, one per row.

        Returns
        -------
        x : Tensor
            ``(n, N D)`` configurations with the same centres of mass.
        log_det : Tensor
            ``(n,)`` values of ``int_0^1 div v dt``, in nats.
        """
        return self._solve(z, 0.0, 1.0)


def centred_log_prob(flow: EquivariantFlow, x: nn.Tensor | npt.ArrayLike) -> nn.Tensor:
    """The log-density of centred configurations, on the ``(N - 1) D``-dimensional space.

    The base is the standard normal restricted to configurations with centre of mass zero.

    Parameters
    ----------
    flow : EquivariantFlow
        The model.
    x : array_like or Tensor
        ``(n, N D)`` configurations whose centre of mass is the origin.

    Returns
    -------
    Tensor
        ``(n,)`` log-densities in nats, differentiable in the parameters.

    Examples
    --------
    >>> round(centred_log_prob(EquivariantFlow(2), np.zeros((1, 4))).item(), 6)  # -log(2 pi)
    -1.837877
    """
    z, ld = flow.forward_and_log_det(as_tensor(x))
    return standard_normal_log_prob(z) + ld + float(0.5 * flow.field.space * np.log(2 * np.pi))
