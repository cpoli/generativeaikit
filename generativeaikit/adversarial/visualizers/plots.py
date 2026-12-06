"""Plots for :mod:`generativeaikit.adversarial`: each takes ``ax=None`` and returns the ``Axes``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes

from generativeaikit.adversarial.core.base import GameTrajectory, ModeCoverage, ParallelLines

__all__: list[str] = [
    "plot_codebook_usage",
    "plot_curves",
    "plot_image_grid",
    "plot_mode_counts",
    "plot_parallel_lines",
    "plot_samples_2d",
    "plot_trajectories",
    "plot_tradeoff",
]

_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def _smooth(y: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
    if window <= 1 or y.size < window:
        return y
    return np.convolve(y, np.ones(window) / window, mode="valid")


def plot_samples_2d(
    samples: npt.ArrayLike,
    means: npt.ArrayLike | None = None,
    real: npt.ArrayLike | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Scatter 2D generator samples over the real data and the mixture means.

    Parameters
    ----------
    samples : array_like
        ``(n, 2)`` generated points.
    means : array_like, optional
        ``(k, 2)`` mode centres, drawn as crosses.
    real : array_like, optional
        ``(m, 2)`` real points, drawn in grey underneath.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    if real is not None:
        r = np.asarray(real)
        ax.scatter(r[:, 0], r[:, 1], s=4, color=_REFERENCE, alpha=0.5, label="real")
    x = np.asarray(samples)
    ax.scatter(x[:, 0], x[:, 1], s=4, color=_OBSERVED, alpha=0.6, label="generated")
    if means is not None:
        m = np.asarray(means)
        ax.scatter(m[:, 0], m[:, 1], marker="x", s=60, color=_HIGHLIGHT, label="modes")
    ax.set_aspect("equal")
    return ax


def plot_mode_counts(coverage: ModeCoverage, ax: Axes | None = None) -> Axes:
    """Bar chart of samples near each mode; modes below the coverage bar are red.

    Parameters
    ----------
    coverage : ~generativeaikit.adversarial.core.base.ModeCoverage
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    counts = coverage.counts
    fair = float(counts.sum()) / max(len(counts), 1)
    order = np.sort(counts)[::-1]
    covered = np.zeros(len(counts), dtype=bool)
    covered[: coverage.covered] = True
    colours = [_OBSERVED if c else _HIGHLIGHT for c in covered]
    ax.bar(np.arange(len(counts)), order, color=colours)
    ax.axhline(fair, color=_REFERENCE, linestyle="--", label="uniform share")
    ax.set_xlabel("mode (sorted by count)")
    ax.set_ylabel("samples")
    ax.set_title(f"{coverage.covered}/{len(counts)} modes, {coverage.high_quality:.0%} on a mode")
    return ax


def plot_curves(
    curves: Mapping[str, npt.ArrayLike],
    smooth: int = 1,
    log: bool = False,
    ax: Axes | None = None,
) -> Axes:
    """One line per named training curve, optionally with a moving average.

    Parameters
    ----------
    curves : mapping of str to array_like
        Label to ``(steps,)`` values.
    smooth : int
        Moving-average window; 1 draws the raw values.
    log : bool
        Logarithmic y-axis.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    for label, y in curves.items():
        raw = np.asarray(y, dtype=np.float64)
        values = _smooth(raw, smooth)
        ax.plot(np.arange(raw.size - values.size, raw.size), values, label=label)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("step")
    if len(curves) > 1:
        ax.legend()
    return ax


def plot_image_grid(images: npt.ArrayLike, columns: int = 8, ax: Axes | None = None) -> Axes:
    """Tile ``(n, C, H, W)`` images (grey for ``C = 1``, RGB for ``C = 3``) into one grid.

    Parameters
    ----------
    images : array_like
        Images with values in ``[0, 1]`` (clipped).
    columns : int
        Images per row.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    x = np.clip(np.asarray(images, dtype=np.float64), 0.0, 1.0)
    n, c, h, w = x.shape
    cols = min(columns, n)
    rows = -(-n // cols)
    grid = np.ones((rows * (h + 1) + 1, cols * (w + 1) + 1, c))
    for i in range(n):
        r, k = divmod(i, cols)
        grid[1 + r * (h + 1) : 1 + r * (h + 1) + h, 1 + k * (w + 1) : 1 + k * (w + 1) + w] = x[
            i
        ].transpose(1, 2, 0)
    if c == 1:
        ax.imshow(grid[:, :, 0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    else:
        ax.imshow(grid, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def plot_trajectories(trajectories: Mapping[str, GameTrajectory], ax: Axes | None = None) -> Axes:
    """Paths of a two-parameter game in the ``(generator, discriminator)`` plane.

    Parameters
    ----------
    trajectories : mapping of str to ~generativeaikit.adversarial.core.base.GameTrajectory
        Label to trajectory; each path starts at a dot.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    for label, t in trajectories.items():
        (line,) = ax.plot(t.path[:, 0], t.path[:, 1], label=label, linewidth=1)
        ax.plot(t.path[0, 0], t.path[0, 1], "o", color=line.get_color())
    ax.plot(0, 0, "*", color=_HIGHLIGHT, markersize=12)
    ax.set_xlabel(r"generator $\theta$")
    ax.set_ylabel(r"discriminator $\psi$")
    ax.set_aspect("equal")
    ax.legend()
    return ax


def plot_parallel_lines(result: ParallelLines, ax: Axes | None = None) -> Axes:
    """The four distances between two parallel segments against their offset.

    Parameters
    ----------
    result : ~generativeaikit.adversarial.core.base.ParallelLines
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    kl = np.where(np.isfinite(result.kl), result.kl, np.nan)
    ax.plot(result.theta, result.wasserstein, label="Wasserstein-1", color=_OBSERVED)
    ax.plot(result.theta, result.jensen_shannon, label="Jensen-Shannon")
    ax.plot(result.theta, result.total_variation, label="total variation", linestyle=":")
    ax.plot(result.theta, kl, "o", label="KL (inf off zero)", color=_HIGHLIGHT)
    ax.set_xlabel(r"offset $\theta$")
    ax.set_ylabel("distance")
    ax.legend()
    return ax


def plot_tradeoff(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    labels: Sequence[str],
    xlabel: str = "diversity",
    ylabel: str = "fidelity",
    ax: Axes | None = None,
) -> Axes:
    """A curve of paired metrics with each point annotated (e.g. truncation thresholds).

    Parameters
    ----------
    x, y : array_like
        ``(k,)`` values of the two metrics.
    labels : sequence of str
        One annotation per point.
    xlabel, ylabel : str
        Axis labels.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    xs, ys = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ax.plot(xs, ys, "o-", color=_OBSERVED)
    for xi, yi, label in zip(xs, ys, labels, strict=True):
        ax.annotate(label, (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax


def plot_codebook_usage(usage: npt.ArrayLike, ax: Axes | None = None) -> Axes:
    """Bar chart of how often each codebook entry is chosen; unused codes are red.

    Parameters
    ----------
    usage : array_like
        ``(K,)`` counts.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    counts = np.asarray(usage)
    colours = [_OBSERVED if c else _HIGHLIGHT for c in counts]
    ax.bar(np.arange(counts.size), np.maximum(counts, 0.2), color=colours)
    ax.set_xlabel("code")
    ax.set_ylabel("uses")
    ax.set_title(f"{int((counts > 0).sum())}/{counts.size} codes used")
    return ax
