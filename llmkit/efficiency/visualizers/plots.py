"""Plots for :mod:`llmkit.efficiency`: each function takes ``ax=None`` and returns the
``Axes``."""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes

__all__: list[str] = [
    "plot_bars",
    "plot_curves",
    "plot_histogram",
    "plot_matrix",
    "plot_sweep",
]

_BASELINE = "#94a3b8"
_HIGHLIGHT = "#dc2626"


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def _baseline(ax: Axes, baseline: float | None) -> None:
    if baseline is not None:
        ax.axhline(baseline, color=_BASELINE, linestyle="--", label="baseline")


def plot_sweep(
    x: npt.ArrayLike,
    curves: Mapping[str, npt.ArrayLike],
    baseline: float | None = None,
    xlabel: str = "bits",
    ylabel: str = "perplexity",
    log: bool = False,
    ax: Axes | None = None,
) -> Axes:
    """One marked line per method against a shared sweep (bits, sparsity, rank, ...).

    Parameters
    ----------
    x : array_like
        ``(n,)`` sweep values.
    curves : mapping of str to array_like
        Method name to ``(n,)`` metric values.
    baseline : float, optional
        Uncompressed value, drawn as a dashed horizontal line.
    xlabel, ylabel : str
        Axis labels.
    log : bool
        Logarithmic y-axis.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    xs = np.asarray(x, dtype=np.float64)
    for label, y in curves.items():
        ax.plot(xs, np.asarray(y, dtype=np.float64), marker="o", label=label)
    _baseline(ax, baseline)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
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
        values = raw
        if 1 < smooth <= raw.size:
            values = np.convolve(raw, np.ones(smooth) / smooth, mode="valid")
        ax.plot(np.arange(raw.size - values.size, raw.size), values, label=label)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("step")
    if len(curves) > 1:
        ax.legend()
    return ax


def plot_bars(
    values: Mapping[str, float],
    baseline: float | None = None,
    ylabel: str = "",
    highlight: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """One bar per labelled value, with an optional baseline and one highlighted bar.

    Parameters
    ----------
    values : mapping of str to float
        Label to value, drawn in order.
    baseline : float, optional
        Reference value, drawn as a dashed horizontal line.
    ylabel : str
        Y-axis label.
    highlight : str, optional
        Label of the bar to draw in red.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    labels = list(values)
    colors = [_HIGHLIGHT if label == highlight else "C0" for label in labels]
    ax.bar(labels, [float(values[k]) for k in labels], color=colors)
    _baseline(ax, baseline)
    ax.set_ylabel(ylabel)
    return ax


def plot_matrix(
    matrix: npt.ArrayLike,
    title: str = "",
    cmap: str = "viridis",
    colorbar: bool = True,
    ax: Axes | None = None,
) -> Axes:
    """Draw a matrix (attention weights, masks, block tables, routing) as an image.

    Parameters
    ----------
    matrix : array_like
        ``(rows, cols)`` values; booleans are drawn as 0 and 1.
    title : str
        Axes title.
    cmap : str
        Matplotlib colormap name.
    colorbar : bool
        Add a colorbar.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    image = ax.imshow(np.asarray(matrix, dtype=np.float64), cmap=cmap, aspect="auto")
    if colorbar:
        ax.figure.colorbar(image, ax=ax)
    ax.set_title(title)
    return ax


def plot_histogram(
    values: npt.ArrayLike,
    levels: npt.ArrayLike | None = None,
    bins: int = 60,
    ax: Axes | None = None,
) -> Axes:
    """Histogram of weights, with the quantization levels as vertical lines.

    Parameters
    ----------
    values : array_like
        Values to histogram (flattened).
    levels : array_like, optional
        Representable values, drawn as thin red lines.
    bins : int
        Number of bins.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    ax.hist(np.ravel(np.asarray(values, dtype=np.float64)), bins=bins, color="C0", alpha=0.8)
    if levels is not None:
        for level in np.ravel(np.asarray(levels, dtype=np.float64)):
            ax.axvline(level, color=_HIGHLIGHT, linewidth=0.8)
    ax.set_xlabel("value")
    ax.set_ylabel("count")
    return ax
