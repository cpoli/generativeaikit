"""Plots for :mod:`generativeaikit.attention`: each takes ``ax=None`` and returns the
``Axes``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from generativeaikit.attention.core.base import PositionLoss, SaturationResult, SinkProfile

__all__: list[str] = [
    "plot_attention",
    "plot_bars",
    "plot_curves",
    "plot_mask",
    "plot_position_loss",
    "plot_saturation",
    "plot_sink_mass",
    "plot_tradeoff",
]

_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def plot_attention(
    weights: np.ndarray,
    ax: Axes | None = None,
    xlabels: Sequence[str] | None = None,
    ylabels: Sequence[str] | None = None,
    title: str = "",
) -> Axes:
    """An attention matrix ``(queries, keys)``, darker for more weight.

    Parameters
    ----------
    weights : numpy.ndarray
        Shape ``(T, S)``, rows summing to one.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.
    xlabels, ylabels : sequence of str, optional
        Key and query tick labels.
    title : str
        Axes title.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.imshow(weights, cmap="Blues", vmin=0, aspect="auto")
    if xlabels is not None:
        ax.set_xticks(range(len(xlabels)), list(xlabels))
    if ylabels is not None:
        ax.set_yticks(range(len(ylabels)), list(ylabels))
    ax.set_xlabel("key")
    ax.set_ylabel("query")
    ax.set_title(title)
    return ax


def plot_mask(mask: np.ndarray, ax: Axes | None = None, title: str = "") -> Axes:
    """A boolean mask (``True`` blocks a pair) with the allowed pairs filled.

    Parameters
    ----------
    mask : numpy.ndarray
        ``(T, S)`` booleans.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.
    title : str
        Axes title.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.imshow(~np.asarray(mask, bool), cmap="Greys", vmin=0, vmax=1.5)
    ax.set_xlabel("key")
    ax.set_ylabel("query")
    ax.set_title(title)
    return ax


def plot_curves(
    curves: Mapping[str, np.ndarray],
    ax: Axes | None = None,
    x: np.ndarray | None = None,
    xlabel: str = "step",
    ylabel: str = "loss",
    logy: bool = False,
    title: str = "",
) -> Axes:
    """One line per named curve, against ``x`` or the index.

    Parameters
    ----------
    curves : mapping of str to numpy.ndarray
        A ``(T,)`` curve per legend label.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.
    x : numpy.ndarray, optional
        Shared x values; defaults to ``0 .. T - 1``.
    xlabel, ylabel : str
        Axis labels.
    logy : bool
        Use a logarithmic y axis.
    title : str
        Axes title.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name, y in curves.items():
        y = np.asarray(y)
        ax.plot(np.arange(len(y)) if x is None else x, y, label=name)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    return ax


def plot_bars(
    values: Mapping[str, float],
    ax: Axes | None = None,
    ylabel: str = "",
    reference: float | None = None,
    title: str = "",
) -> Axes:
    """A bar per named value, with an optional dashed reference line.

    Parameters
    ----------
    values : mapping of str to float
        Bar heights by label.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.
    ylabel : str
        Y-axis label.
    reference : float, optional
        Height of the dashed line.
    title : str
        Axes title.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.bar(list(values), list(values.values()), color=_OBSERVED)
    if reference is not None:
        ax.axhline(reference, color=_REFERENCE, linestyle="--")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return ax


def plot_position_loss(
    results: Mapping[str, PositionLoss],
    ax: Axes | None = None,
    train_length: int | None = None,
    metric: str = "loss",
    title: str = "",
) -> Axes:
    """Loss (or ``metric="accuracy"``) against position, one line per scheme.

    Parameters
    ----------
    results : mapping of str to PositionLoss
        One result per scheme.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.
    train_length : int, optional
        Shades the positions beyond those seen in training.
    metric : {"loss", "accuracy"}
        The field to plot.
    title : str
        Axes title.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Raises
    ------
    ValueError
        ``metric`` is neither ``"loss"`` nor ``"accuracy"``.
    """
    if metric not in ("loss", "accuracy"):
        raise ValueError(f'metric must be "loss" or "accuracy", not {metric!r}')
    ax = _axes(ax)
    for name, r in results.items():
        ax.plot(r.positions, getattr(r, metric), label=name)
    if train_length is not None:
        ax.axvspan(train_length - 0.5, ax.get_xlim()[1], color=_REFERENCE, alpha=0.2)
    ax.set_xlabel("position")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.legend()
    return ax


def plot_saturation(results: Sequence[SaturationResult], ax: Axes | None = None) -> Axes:
    """Softmax Jacobian norm against head dimension, scaled and unscaled.

    Parameters
    ----------
    results : sequence of SaturationResult
        One result per scaling.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for r in results:
        ax.plot(r.dims, r.jacobian_norm, "o-", label="scaled" if r.scaled else "unscaled")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("head dimension d")
    ax.set_ylabel("softmax Jacobian norm")
    ax.legend()
    return ax


def plot_tradeoff(
    cache: Mapping[str, float],
    quality: Mapping[str, float],
    ax: Axes | None = None,
    ylabel: str = "loss",
) -> Axes:
    """Quality against KV-cache bytes, one labelled point per variant.

    Parameters
    ----------
    cache : mapping of str to float
        KV-cache bytes per token by variant.
    quality : mapping of str to float
        Quality (for example loss) by variant.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.
    ylabel : str
        Y-axis label.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name in cache:
        ax.scatter(cache[name], quality[name], color=_OBSERVED)
        ax.annotate(name, (cache[name], quality[name]), textcoords="offset points", xytext=(4, 4))
    ax.set_xlabel("KV-cache bytes per token")
    ax.set_ylabel(ylabel)
    return ax


def plot_sink_mass(profile: SinkProfile, ax: Axes | None = None) -> Axes:
    """Attention mass on token 0 per layer and head, against the uniform baseline.

    Parameters
    ----------
    profile : SinkProfile
        Mass per layer and head.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    L, H = profile.mass.shape
    labels = [f"L{layer}H{head}" for layer in range(L) for head in range(H)]
    ax.bar(labels, profile.mass.ravel(), color=_HIGHLIGHT)
    ax.axhline(profile.uniform, color=_REFERENCE, linestyle="--", label="uniform")
    ax.set_ylabel("mass on token 0")
    ax.legend()
    return ax
