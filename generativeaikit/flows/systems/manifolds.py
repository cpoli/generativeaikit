"""Flows on circles, tori and spheres.

Angles and directions do not live in ``R^d``: a flow that treats an angle as a real number
breaks at the seam between ``-pi`` and ``pi`` and spills mass past it. Rezende et al. (2020)
built flows from maps of the circle onto itself. The one used here is the Moebius map, for
``z`` on the unit circle and ``|w| < 1``,

``h_w(z) = (1 - |w|^2) / |z - w|^2 (z - w) - w``, with
``d theta' / d theta = (1 - |w|^2) / |z - w|^2``,

whose inverse is ``h_{-w}``. :class:`TorusFlow` couples the angles by letting ``w`` for one
half depend on the other half. Angles are carried as unit vectors ``(cos, sin)``, so
everything is smooth across the seam.

Riemannian flow matching (Chen and Lipman 2023) needs no special layers. On the sphere the
path from ``x_0`` to ``x_1`` is the geodesic, the target is its velocity, and the field is
projected onto the tangent plane. With ``f`` any map into ``R^3``, the projected field
``v = f - (x . f) x`` has divergence ``tr(J) - x^T J x - 2 x . f`` on the unit sphere, which
gives exact densities.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.flows.core.base import FitResult, MatchingResult
from generativeaikit.flows.systems.continuous import State, rk4
from generativeaikit.flows.systems.networks import TanhMLP

__all__ = [
    "SphereField",
    "TorusFlow",
    "fit_sphere_matching",
    "fit_torus",
    "integrate_sphere",
    "mobius",
    "sphere_geodesic",
    "sphere_log_prob",
    "uniform_sphere",
]

Array = npt.NDArray[np.float64]

_ALL = slice(None)
MAX_RADIUS = 0.95
"""Largest ``|w|`` produced by :class:`TorusFlow`."""


def mobius(z: nn.Tensor, w: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
    """The Moebius map of the unit circle onto itself and its log angular derivative.

    Parameters
    ----------
    z : Tensor
        ``(..., 2)`` unit vectors.
    w : Tensor
        ``(..., 2)`` points strictly inside the unit disc. Mass is pushed away from the
        direction of ``w``; ``-w`` gives the inverse map.

    Returns
    -------
    out : Tensor
        ``(..., 2)`` unit vectors.
    log_slope : Tensor
        ``(...)`` values of ``log d theta' / d theta``, in nats.

    Examples
    --------
    >>> z, w = nn.Tensor(np.array([[0.0, 1.0]])), nn.Tensor(np.array([[0.5, 0.0]]))
    >>> out, log_slope = mobius(z, w)
    >>> back, log_slope_back = mobius(out, w * -1.0)
    >>> bool(np.allclose(back.data, z.data) and np.allclose(log_slope.data, -log_slope_back.data))
    True
    """
    diff = z - w
    slope = (1.0 - (w * w).sum(axis=-1, keepdims=True)) / (diff * diff).sum(axis=-1, keepdims=True)
    return slope * diff - w, nn.log(nn.getitem(slope, (..., 0)))


class TorusFlow(nn.Module):
    """A flow on the ``d``-torus made of Moebius coupling layers, with a uniform base.

    Parameters
    ----------
    dim : int
        Number of angles, at least 2.
    layers : int
        Coupling layers; even ones change the second half of the angles, odd ones the first.
    hidden : sequence of int
        Hidden widths of each conditioner.
    rng : Generator or int
        Initialization seed or generator.

    Raises
    ------
    ValueError
        ``dim < 2``.

    References
    ----------
    Rezende, D. J. et al. (2020). Normalizing flows on tori and spheres. ICML, PMLR 119,
    8083-8092.

    Examples
    --------
    >>> f = TorusFlow(2, rng=0)
    >>> grid = (np.arange(40) + 0.5) * 2 * np.pi / 40 - np.pi
    >>> angles = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    >>> round(float(np.exp(f.log_prob(angles).data).mean() * (2 * np.pi) ** 2), 6)
    1.0
    """

    def __init__(
        self,
        dim: int,
        layers: int = 6,
        hidden: Sequence[int] = (32, 32),
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if dim < 2:
            raise ValueError(f"dim must be at least 2, not {dim}")
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.dim = dim
        halves = (np.arange(dim // 2), np.arange(dim // 2, dim))
        self.splits = [halves if i % 2 == 0 else halves[::-1] for i in range(layers)]
        self.nets = [
            TanhMLP([2 * len(keep), *hidden, 2 * len(change)], scale=0.1, rng=gen)
            for keep, change in self.splits
        ]

    def _couple(self, z: nn.Tensor, i: int, sign: float) -> tuple[nn.Tensor, nn.Tensor]:
        keep, change = self.splits[i]
        zk, zc = nn.getitem(z, (_ALL, keep)), nn.getitem(z, (_ALL, change))
        raw = nn.reshape(self.nets[i](nn.reshape(zk, (z.shape[0], -1))), zc.shape)
        radius = (1.0 + (raw * raw).sum(axis=-1, keepdims=True)) ** 0.5
        out, log_slope = mobius(zc, raw / radius * (sign * MAX_RADIUS))
        order = np.argsort(np.concatenate([keep, change]))
        return nn.getitem(nn.concat([zk, out], axis=1), (_ALL, order)), log_slope.sum(axis=1)

    def log_prob(self, angles: npt.ArrayLike) -> nn.Tensor:
        """The exact log-density of each row, per radian in every coordinate.

        Parameters
        ----------
        angles : array_like
            ``(n, d)`` angles in radians, taken modulo ``2 pi``.

        Returns
        -------
        Tensor
            ``(n,)`` log-densities in nats, differentiable in the parameters.
        """
        a = np.asarray(angles, dtype=np.float64)
        z = nn.Tensor(np.stack([np.cos(a), np.sin(a)], axis=-1))
        total = nn.Tensor(np.full(len(a), -self.dim * np.log(2 * np.pi)))
        for i in range(len(self.nets)):
            z, ld = self._couple(z, i, 1.0)
            total = total + ld
        return total

    def sample(self, n: int, seed: int | np.random.Generator = 0) -> Array:
        """Push uniform angles through the inverse layers.

        Parameters
        ----------
        n : int
            Number of samples.
        seed : int or Generator
            Seed or generator of the uniform angles.

        Returns
        -------
        numpy.ndarray
            ``(n, d)`` angles in ``[-pi, pi]``.
        """
        gen = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        a = gen.uniform(-np.pi, np.pi, size=(n, self.dim))
        with nn.no_grad():
            z = nn.Tensor(np.stack([np.cos(a), np.sin(a)], axis=-1))
            for i in reversed(range(len(self.nets))):
                z, _ = self._couple(z, i, -1.0)
        return np.asarray(np.arctan2(z.data[..., 1], z.data[..., 0]))


def fit_torus(
    flow: TorusFlow,
    angles: npt.ArrayLike,
    steps: int = 500,
    batch: int = 128,
    lr: float = 5e-3,
    seed: int = 0,
) -> FitResult:
    """Fit a torus flow by maximum likelihood with Adam on random minibatches.

    Parameters
    ----------
    flow : TorusFlow
        The model, trained in place.
    angles : array_like
        ``(n, d)`` angles in radians.
    steps, batch : int
        Adam steps and minibatch size.
    lr : float
        Learning rate.
    seed : int
        Minibatch seed.

    Returns
    -------
    FitResult
        The negative log-likelihood (nats per sample) at every step.

    Examples
    --------
    >>> a = np.random.default_rng(0).normal(np.pi, 0.5, size=(128, 2))
    >>> r = fit_torus(TorusFlow(2, layers=2, hidden=[8], rng=0), a, steps=40)
    >>> bool(r.losses[-1] < r.losses[0])
    True
    """
    A = np.asarray(angles, dtype=np.float64)
    gen = np.random.default_rng(seed)
    opt = nn.Adam(flow.parameters(), lr=lr)
    losses = np.empty(steps)
    start = time.perf_counter()
    for i in range(steps):
        loss = flow.log_prob(A[gen.integers(0, len(A), size=min(batch, len(A)))]).mean() * -1.0
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses[i] = loss.item()
    return FitResult(losses=losses, seconds=time.perf_counter() - start)


def uniform_sphere(n: int, seed: int | np.random.Generator = 0) -> Array:
    """Independent uniform points on the unit sphere in ``R^3``.

    Parameters
    ----------
    n : int
        Number of points.
    seed : int or Generator
        Seed or generator.

    Returns
    -------
    numpy.ndarray
        ``(n, 3)`` unit vectors.

    Examples
    --------
    >>> bool(np.allclose(np.linalg.norm(uniform_sphere(5), axis=1), 1))
    True
    """
    gen = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    x = gen.normal(size=(n, 3))
    return np.asarray(x / np.linalg.norm(x, axis=1, keepdims=True))


def sphere_geodesic(x0: npt.ArrayLike, x1: npt.ArrayLike, t: npt.ArrayLike) -> tuple[Array, Array]:
    """Points and velocities on the great-circle arcs from ``x0`` to ``x1``.

    Parameters
    ----------
    x0, x1 : array_like
        ``(n, 3)`` unit vectors, no pair being antipodal.
    t : array_like
        ``(n,)`` times in ``[0, 1]``, or one time for all rows.

    Returns
    -------
    xt : numpy.ndarray
        ``(n, 3)`` unit vectors, ``x0`` at ``t = 0`` and ``x1`` at ``t = 1``.
    ut : numpy.ndarray
        ``(n, 3)`` velocities, tangent at ``xt``, with the arc length as their norm.

    Examples
    --------
    >>> xt, ut = sphere_geodesic([[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]], 0.5)
    >>> bool(np.allclose(xt, [[2**-0.5, 2**-0.5, 0.0]]))
    True
    >>> bool(np.isclose(np.linalg.norm(ut), np.pi / 2))
    True
    """
    a, b = np.asarray(x0, dtype=np.float64), np.asarray(x1, dtype=np.float64)
    s = np.broadcast_to(np.asarray(t, dtype=np.float64), (len(a),))[:, None]
    cos = np.clip((a * b).sum(axis=1, keepdims=True), -1.0, 1.0)
    perp = b - cos * a
    norm = np.linalg.norm(perp, axis=1, keepdims=True)
    angle = np.arctan2(norm, cos)
    e = perp / np.maximum(norm, 1e-300)  # the unit tangent at x0 towards x1
    xt = np.cos(s * angle) * a + np.sin(s * angle) * e
    return xt, angle * (np.cos(s * angle) * e - np.sin(s * angle) * a)


class SphereField(nn.Module):
    """A time-dependent tangent vector field on the unit sphere in ``R^3``.

    A tanh network ``f(x, t)`` in ``R^3``, projected onto the tangent plane at ``x``.

    Parameters
    ----------
    hidden : sequence of int
        Hidden widths of the network.
    rng : Generator or int
        Initialization seed or generator.

    Examples
    --------
    >>> x = uniform_sphere(4)
    >>> v = SphereField(hidden=[8], rng=0)(nn.Tensor(x), 0.5).data
    >>> bool(np.allclose((v * x).sum(axis=1), 0, atol=1e-12))
    True
    """

    def __init__(
        self, hidden: Sequence[int] = (64, 64), rng: np.random.Generator | int = DEFAULT_SEED
    ) -> None:
        super().__init__()
        self.net = TanhMLP([3, *hidden, 3], time=True, rng=rng)

    def forward(self, x: nn.Tensor, t: float | npt.ArrayLike) -> nn.Tensor:
        """The tangent velocity at each row.

        Parameters
        ----------
        x : Tensor
            ``(n, 3)`` unit vectors.
        t : float or array_like
            One time for all rows or ``(n,)`` times.

        Returns
        -------
        Tensor
            ``(n, 3)`` velocities orthogonal to ``x``.
        """
        f: nn.Tensor = self.net(x, t)
        return f - (f * x).sum(axis=1, keepdims=True) * x

    def divergence(self, x: nn.Tensor, t: float | npt.ArrayLike) -> nn.Tensor:
        """The divergence of the field on the sphere, in closed form.

        Parameters
        ----------
        x : Tensor
            ``(n, 3)`` unit vectors.
        t : float or array_like
            One time for all rows or ``(n,)`` times.

        Returns
        -------
        Tensor
            ``(n,)`` values of ``tr(J) - x^T J x - 2 x . f`` with ``J = df/dx``.
        """
        f: nn.Tensor = self.net(x, t)
        radial = (self.net.jvp(x, x, t) * x).sum(axis=1)
        return self.net.trace(x, t) - radial - (f * x).sum(axis=1) * 2.0


def fit_sphere_matching(
    field: SphereField,
    data: npt.ArrayLike,
    steps: int = 1000,
    batch: int = 256,
    lr: float = 5e-3,
    seed: int = 0,
) -> MatchingResult:
    """Riemannian flow matching on the sphere, from the uniform distribution to ``data``.

    Each step regresses the field on the velocities of geodesics between uniform points and
    data points at uniform times. No ODE is solved.

    Parameters
    ----------
    field : SphereField
        The field, trained in place.
    data : array_like
        ``(n, 3)`` unit vectors.
    steps, batch : int
        Adam steps and minibatch size.
    lr : float
        Learning rate.
    seed : int
        Seed of the minibatches, the base points and the times.

    Returns
    -------
    MatchingResult
        The regression loss at every step, with ``method="geodesic"``.

    References
    ----------
    Chen, R. T. Q. and Lipman, Y. (2024). Flow matching on general geometries. ICLR.

    Examples
    --------
    >>> x = uniform_sphere(64) + np.array([0.0, 0.0, 3.0])
    >>> x /= np.linalg.norm(x, axis=1, keepdims=True)
    >>> r = fit_sphere_matching(SphereField(hidden=[16], rng=0), x, steps=50, batch=64)
    >>> bool(r.losses[-10:].mean() < r.losses[:10].mean()), r.method
    (True, 'geodesic')
    """
    X = np.asarray(data, dtype=np.float64)
    gen = np.random.default_rng(seed)
    opt = nn.Adam(field.parameters(), lr=lr)
    losses = np.empty(steps)
    start = time.perf_counter()
    for i in range(steps):
        x1 = X[gen.integers(0, len(X), size=min(batch, len(X)))]
        t = gen.uniform(size=len(x1))
        xt, ut = sphere_geodesic(uniform_sphere(len(x1), gen), x1, t)
        diff = field(nn.Tensor(xt), t) - ut
        loss = (diff * diff).sum(axis=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses[i] = loss.item()
    return MatchingResult(losses=losses, seconds=time.perf_counter() - start, method="geodesic")


def _sphere_solve(
    field: SphereField, x: npt.ArrayLike, t0: float, t1: float, steps: int
) -> tuple[Array, Array]:
    def rhs(state: State, t: float) -> State:
        return field(state[0], t), field.divergence(state[0], t)

    y, ell = np.asarray(x, dtype=np.float64), np.zeros(len(np.asarray(x)))
    h = (t1 - t0) / steps
    with nn.no_grad():
        for i in range(steps):
            a = t0 + i * h
            out, acc = rk4(rhs, (nn.Tensor(y), nn.Tensor(ell)), a, a + h, 1)
            y = out.data / np.linalg.norm(out.data, axis=1, keepdims=True)
            ell = acc.data
    return y, ell


def integrate_sphere(field: SphereField, x0: npt.ArrayLike, steps: int = 20) -> Array:
    """Carry base points to ``t = 1``, renormalizing onto the sphere after each RK4 step.

    Parameters
    ----------
    field : SphereField
        The field.
    x0 : array_like
        ``(n, 3)`` unit vectors, for samples drawn with :func:`uniform_sphere`.
    steps : int
        RK4 steps.

    Returns
    -------
    numpy.ndarray
        ``(n, 3)`` unit vectors.

    Examples
    --------
    >>> y = integrate_sphere(SphereField(hidden=[8], rng=0), uniform_sphere(5))
    >>> bool(np.allclose(np.linalg.norm(y, axis=1), 1))
    True
    """
    return _sphere_solve(field, x0, 0.0, 1.0, steps)[0]


def sphere_log_prob(field: SphereField, x: npt.ArrayLike, steps: int = 20) -> Array:
    """The log-density at each point, per unit area of the sphere.

    Integrates back to the uniform base, whose density is ``1 / (4 pi)``, accumulating the
    exact divergence.

    Parameters
    ----------
    field : SphereField
        The field.
    x : array_like
        ``(n, 3)`` unit vectors.
    steps : int
        RK4 steps.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` log-densities in nats.

    Examples
    --------
    >>> x = uniform_sphere(20000)
    >>> mass = 4 * np.pi * np.exp(sphere_log_prob(SphereField(hidden=[8], rng=0), x, 5)).mean()
    >>> bool(np.isclose(mass, 1, atol=0.02))
    True
    """
    return np.asarray(_sphere_solve(field, x, 1.0, 0.0, steps)[1] - np.log(4 * np.pi))
