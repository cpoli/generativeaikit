"""Plots for :mod:`generativeaikit.recurrent`: each takes ``ax=None`` and returns the ``Axes``."""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from generativeaikit.recurrent.core.base import CapacityCurve, FloatArray, GradientFlow, RecallCurve

__all__: list[str] = [
    "plot_capacity",
    "plot_curves",
    "plot_gradient_flow",
    "plot_heatmap",
    "plot_recall_curve",
    "plot_sequence",
]

_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"


def _axes(ax: Axes | None) -> Axes:
    return plt.subplots(figsize=(6, 4))[1] if ax is None else ax


def plot_curves(
    curves: Mapping[str, FloatArray],
    x: FloatArray | None = None,
    ax: Axes | None = None,
    xlabel: str = "step",
    ylabel: str = "loss",
    logy: bool = False,
) -> Axes:
    """One line per named curve, for example training losses of several models.

    Parameters
    ----------
    curves : mapping of str to numpy.ndarray
        A ``(T,)`` curve per legend label.
    x : numpy.ndarray, optional
        Shared x values; defaults to ``0 .. T - 1``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.
    xlabel, ylabel : str
        Axis labels.
    logy : bool
        Use a logarithmic y axis.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name, y in curves.items():
        xs = np.arange(len(y)) if x is None else x
        ax.plot(xs, y, label=name)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    return ax


def plot_recall_curve(
    curve: RecallCurve, ax: Axes | None = None, xlabel: str = "stored pairs"
) -> Axes:
    """Accuracy of each memory against the swept quantity; softmax attention is dashed.

    Parameters
    ----------
    curve : generativeaikit.recurrent.core.base.RecallCurve
        The accuracies to draw, one line per memory.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.
    xlabel : str
        Label of the x axis, the quantity that was swept.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name, acc in zip(curve.methods, curve.accuracy, strict=True):
        if name == "softmax":
            ax.plot(curve.x, acc, marker="o", label=name, ls="--", color="black")
        else:
            ax.plot(curve.x, acc, marker="o", label=name)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("recall accuracy")
    ax.legend()
    return ax


def plot_gradient_flow(flows: Mapping[str, GradientFlow], ax: Axes | None = None) -> Axes:
    """Gradient norm against lag on a log scale, one line per model.

    Parameters
    ----------
    flows : mapping of str to generativeaikit.recurrent.core.base.GradientFlow
        A gradient-flow record per legend label.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name, g in flows.items():
        ax.semilogy(g.lags, np.maximum(g.norms, 1e-300), label=name)
    ax.set_xlabel("lag $T - t$")
    ax.set_ylabel("gradient norm")
    ax.legend()
    return ax


def plot_capacity(curve: CapacityCurve, ax: Axes | None = None, critical: float = 0.138) -> Axes:
    """Hopfield recall quality against load, with the critical load marked.

    Parameters
    ----------
    curve : generativeaikit.recurrent.core.base.CapacityCurve
        The recall quality at each load.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.
    critical : float
        Load :math:`P / N` of the dashed line; 0.138 is the Hebb rule's limit for large ``N``.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.plot(curve.loads, curve.success, marker="o", color=_OBSERVED)
    ax.axvline(critical, color=_HIGHLIGHT, ls="--", label=f"$P/N = {critical}$")
    ax.set_xlabel("load $P / N$")
    ax.set_ylabel("recall overlap")
    ax.legend()
    return ax


def plot_heatmap(
    matrix: FloatArray,
    ax: Axes | None = None,
    title: str = "",
    xlabel: str = "key",
    ylabel: str = "query",
) -> Axes:
    """A matrix as an image with a color bar, for example a decay mask or attention weights.

    Parameters
    ----------
    matrix : numpy.ndarray
        ``(rows, columns)`` values; row 0 is drawn at the top.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.
    title : str
        Title of the axes.
    xlabel, ylabel : str
        Axis labels, for the columns and the rows.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    im = ax.imshow(matrix, cmap="viridis", aspect="auto")
    ax.figure.colorbar(im, ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax


def plot_sequence(
    values: FloatArray,
    ax: Axes | None = None,
    labels: tuple[str, ...] | None = None,
    reference: FloatArray | None = None,
    ylabel: str = "value",
) -> Axes:
    """One line per column of values against position, with an optional reference signal.

    Parameters
    ----------
    values : numpy.ndarray
        ``(T,)`` values, or ``(T, k)`` for ``k`` lines.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.
    labels : tuple of str, optional
        Legend label of each line.
    reference : numpy.ndarray, optional
        ``(T,)`` signal drawn in grey behind the lines.
    ylabel : str
        Label of the y axis.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[:, None] if arr.ndim == 1 else arr
    if reference is not None:
        ax.plot(reference, color=_REFERENCE, lw=3, label="reference")
    for j in range(arr.shape[1]):
        ax.plot(arr[:, j], label=None if labels is None else labels[j])
    if labels is not None or reference is not None:
        ax.legend()
    ax.set_xlabel("position $t$")
    ax.set_ylabel(ylabel)
    return ax
