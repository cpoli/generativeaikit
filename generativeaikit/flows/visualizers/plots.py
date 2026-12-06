"""Plots for :mod:`generativeaikit.flows`: each takes ``ax=None`` and returns the ``Axes``."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes

from generativeaikit.flows.core.base import StepsReport

__all__: list[str] = [
    "plot_curves",
    "plot_density",
    "plot_marginal",
    "plot_samples_2d",
    "plot_steps",
    "plot_trajectories",
    "plot_vector_field",
]

_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"

Density = Callable[[npt.NDArray[np.float64]], npt.ArrayLike]
VectorField = Callable[[npt.NDArray[np.float64]], npt.ArrayLike]


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def _grid(lim: float, n: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    g = np.linspace(-lim, lim, n)
    X, Y = np.meshgrid(g, g)
    return np.stack([X.ravel(), Y.ravel()], axis=1), g


def plot_density(
    log_density: Density, lim: float = 4.0, n: int = 100, ax: Axes | None = None
) -> Axes:
    """Shade ``exp(log_density)`` on the square ``[-lim, lim]^2``.

    Parameters
    ----------
    log_density : callable
        ``(m, 2)`` points to ``(m,)`` log densities (or negative energies).
    lim : float
        Half-width of the square.
    n : int
        Grid points per side.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    pts, g = _grid(lim, n)
    logp = np.asarray(log_density(pts), dtype=np.float64).reshape(n, n)
    ax.pcolormesh(g, g, np.exp(logp - np.max(logp)), cmap="Blues", shading="auto")
    ax.set_aspect("equal")
    return ax


def plot_samples_2d(
    samples: npt.ArrayLike, real: npt.ArrayLike | None = None, ax: Axes | None = None
) -> Axes:
    """Scatter 2D samples, optionally over reference points drawn in grey.

    Parameters
    ----------
    samples : array_like
        ``(n, 2)`` model samples.
    real : array_like, optional
        ``(m, 2)`` reference points.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    if real is not None:
        r = np.asarray(real)
        ax.scatter(r[:, 0], r[:, 1], s=3, color=_REFERENCE, alpha=0.5, label="data")
    x = np.asarray(samples)
    ax.scatter(x[:, 0], x[:, 1], s=3, color=_OBSERVED, alpha=0.6, label="model")
    ax.set_aspect("equal")
    return ax


def plot_curves(
    curves: Mapping[str, npt.ArrayLike], log: bool = False, ax: Axes | None = None
) -> Axes:
    """One line per named curve against its index.

    Parameters
    ----------
    curves : mapping of str to array_like
        Label to ``(steps,)`` values.
    log : bool
        Logarithmic y-axis.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    for label, y in curves.items():
        ax.plot(np.asarray(y, dtype=np.float64), label=label)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("step")
    if len(curves) > 1:
        ax.legend()
    return ax


def plot_trajectories(paths: npt.ArrayLike, ax: Axes | None = None) -> Axes:
    """Draw ``(T, n, 2)`` paths from their start (grey) to their end (blue).

    Parameters
    ----------
    paths : array_like
        Positions of ``n`` particles at ``T`` times.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    P = np.asarray(paths, dtype=np.float64)
    ax.plot(P[:, :, 0], P[:, :, 1], color=_OBSERVED, alpha=0.25, linewidth=0.7)
    ax.scatter(P[0, :, 0], P[0, :, 1], s=4, color=_REFERENCE, label="start")
    ax.scatter(P[-1, :, 0], P[-1, :, 1], s=4, color=_OBSERVED, label="end")
    ax.set_aspect("equal")
    return ax


def plot_vector_field(
    field: VectorField, lim: float = 3.0, n: int = 15, ax: Axes | None = None
) -> Axes:
    """Arrows of a 2D vector field on an ``n x n`` grid of ``[-lim, lim]^2``.

    Parameters
    ----------
    field : callable
        ``(m, 2)`` points to ``(m, 2)`` velocities.
    lim : float
        Half-width of the square.
    n : int
        Arrows per side.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    pts, _ = _grid(lim, n)
    v = np.asarray(field(pts), dtype=np.float64)
    ax.quiver(pts[:, 0], pts[:, 1], v[:, 0], v[:, 1], color=_OBSERVED)
    ax.set_aspect("equal")
    return ax


def plot_steps(reports: Mapping[str, StepsReport], ax: Axes | None = None) -> Axes:
    """Euler error against the number of steps, one line per method, on log-log axes.

    Parameters
    ----------
    reports : mapping of str to ~generativeaikit.flows.StepsReport
        Label to report; the legend shows each straightness.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    for label, r in reports.items():
        ax.loglog(r.steps, r.error, marker="o", label=f"{label} (S = {r.straightness:.3f})")
    ax.set_xlabel("Euler steps")
    ax.set_ylabel("endpoint error")
    ax.legend()
    return ax


def plot_marginal(
    values: npt.ArrayLike,
    weights: npt.ArrayLike | None = None,
    reference: tuple[npt.ArrayLike, npt.ArrayLike] | None = None,
    bins: int = 60,
    ax: Axes | None = None,
) -> Axes:
    """Histogram of 1D samples, raw and (optionally) importance-reweighted.

    Parameters
    ----------
    values : array_like
        ``(n,)`` samples, such as the first coordinate of a Boltzmann generator.
    weights : array_like, optional
        ``(n,)`` importance weights for a second, red histogram.
    reference : tuple of array_like, optional
        ``(x, density)`` drawn as a grey curve.
    bins : int
        Histogram bins.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    x = np.asarray(values, dtype=np.float64)
    ax.hist(x, bins=bins, density=True, histtype="step", color=_OBSERVED, label="raw")
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        ax.hist(x, bins=bins, weights=w, density=True, histtype="step", color=_HIGHLIGHT,
                label="reweighted")  # fmt: skip
    if reference is not None:
        ax.plot(*reference, color=_REFERENCE, label="exact")
    ax.legend()
    return ax
