"""Plots for :mod:`generativeaikit.interpretability`: each takes ``ax=None`` and returns the
``Axes``."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from generativeaikit.interpretability.core.base import (
    AttributionGraph,
    GrokRun,
    PatchingResult,
    ShapleyValues,
)

__all__: list[str] = [
    "plot_attention",
    "plot_attribution_graph",
    "plot_bars",
    "plot_curves",
    "plot_feature_geometry",
    "plot_fourier_norms",
    "plot_grokking",
    "plot_heatmap",
    "plot_image_attribution",
    "plot_patching",
    "plot_shapley",
]

_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def plot_heatmap(
    matrix: np.ndarray,
    ax: Axes | None = None,
    xlabels: Sequence[str] | None = None,
    ylabels: Sequence[str] | None = None,
    title: str = "",
    cmap: str = "RdBu_r",
    symmetric: bool = True,
) -> Axes:
    """A labelled matrix, centred at zero when ``symmetric``.

    Parameters
    ----------
    matrix : numpy.ndarray
        ``(r, c)`` values.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.
    xlabels : sequence of str, optional
        One label per column.
    ylabels : sequence of str, optional
        One label per row.
    title : str, optional
        Title of the axes.
    cmap : str, default "RdBu_r"
        Matplotlib colour map.
    symmetric : bool, default True
        Centre the colour scale at zero.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    M = np.asarray(matrix, dtype=float)
    bound = float(np.abs(M).max()) or 1.0
    vmin, vmax = (-bound, bound) if symmetric else (None, None)
    image = ax.imshow(M, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.figure.colorbar(image, ax=ax)
    if xlabels is not None:
        ax.set_xticks(range(len(xlabels)), list(xlabels), rotation=90, fontsize=7)
    if ylabels is not None:
        ax.set_yticks(range(len(ylabels)), list(ylabels), fontsize=7)
    ax.set_title(title)
    return ax


def plot_attention(
    pattern: np.ndarray, tokens: Sequence[str] | None = None, ax: Axes | None = None
) -> Axes:
    """An attention pattern: queries by row, keys by column.

    Parameters
    ----------
    pattern : numpy.ndarray
        ``(T, T)`` attention weights.
    tokens : sequence of str, optional
        One label per position.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = plot_heatmap(pattern, ax, tokens, tokens, cmap="Blues", symmetric=False)
    ax.set_xlabel("key")
    ax.set_ylabel("query")
    return ax


def plot_image_attribution(
    image: np.ndarray, attribution: np.ndarray, ax: Axes | None = None, title: str = ""
) -> Axes:
    """An attribution map over a greyed copy of the image.

    Parameters
    ----------
    image : numpy.ndarray
        ``(H, W, 3)`` or ``(H, W)`` pixels.
    attribution : numpy.ndarray
        ``(H, W)`` attribution per pixel.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.
    title : str, optional
        Title of the axes.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    img = np.asarray(image, dtype=float)
    grey = img.mean(axis=-1) if img.ndim == 3 else img
    A = np.asarray(attribution, dtype=float)
    bound = float(np.abs(A).max()) or 1.0
    ax.imshow(grey, cmap="gray", alpha=0.5)
    ax.imshow(A, cmap="RdBu_r", vmin=-bound, vmax=bound, alpha=0.7)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    return ax


def plot_bars(
    values: np.ndarray,
    labels: Sequence[str] | None = None,
    ax: Axes | None = None,
    errors: np.ndarray | None = None,
    reference: np.ndarray | None = None,
    title: str = "",
) -> Axes:
    """Bars, optionally with error bars and reference markers (exact values, a null).

    Parameters
    ----------
    values : numpy.ndarray
        ``(m,)`` bar heights.
    labels : sequence of str, optional
        One label per bar.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.
    errors : numpy.ndarray, optional
        ``(m,)`` half-lengths of the error bars.
    reference : numpy.ndarray, optional
        ``(m,)`` values drawn as markers over the bars.
    title : str, optional
        Title of the axes.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    v = np.asarray(values, dtype=float)
    x = np.arange(len(v))
    ax.bar(x, v, yerr=errors, color=_OBSERVED, label="estimate")
    if reference is not None:
        ax.plot(x, reference, "D", color=_HIGHLIGHT, label="reference")
        ax.legend()
    ax.axhline(0.0, color=_REFERENCE, lw=0.8)
    ax.set_xticks(x, list(labels) if labels is not None else [str(i) for i in x])
    ax.set_title(title)
    return ax


def plot_shapley(
    estimate: ShapleyValues, exact: ShapleyValues | None = None, ax: Axes | None = None
) -> Axes:
    """Shapley attributions per feature, against the exact values when given.

    Parameters
    ----------
    estimate : ShapleyValues
        The attributions to draw as bars.
    exact : ShapleyValues, optional
        Exact values to draw as markers.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ref = None if exact is None else exact.values
    labels = [f"x{i}" for i in range(len(estimate.values))]
    ax = plot_bars(estimate.values, labels, ax, reference=ref)
    ax.set_ylabel("attribution")
    ax.set_title(f"base value {estimate.base_value:.3f}")
    return ax


def plot_curves(
    x: np.ndarray,
    curves: dict[str, np.ndarray],
    ax: Axes | None = None,
    xlabel: str = "",
    ylabel: str = "",
    logy: bool = False,
) -> Axes:
    """Several named curves against a shared ``x``.

    Parameters
    ----------
    x : numpy.ndarray
        ``(k,)`` shared horizontal values.
    curves : dict of str to numpy.ndarray
        ``{legend label: values}``, each ``(k,)``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.
    xlabel, ylabel : str, optional
        Axis labels.
    logy : bool, default False
        Use a logarithmic vertical axis.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name, y in curves.items():
        ax.plot(x, y, label=name)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    return ax


def plot_grokking(run: GrokRun, ax: Axes | None = None, measures: bool = False) -> Axes:
    """Train and test accuracy, or the losses and progress measures when ``measures``.

    Parameters
    ----------
    run : GrokRun
        A run from :func:`~generativeaikit.interpretability.train_grokking`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.
    measures : bool, default False
        Draw the losses and progress measures instead of the accuracies.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    if measures:
        curves = {
            "train loss": run.train_loss,
            "test loss": run.test_loss,
            "restricted loss": run.restricted_loss,
            "excluded loss": run.excluded_loss,
        }
        return plot_curves(run.steps, curves, ax, "step", "cross-entropy", logy=True)
    curves = {"train": run.train_accuracy, "test": run.test_accuracy}
    return plot_curves(run.steps, curves, ax, "step", "accuracy")


def plot_fourier_norms(norms: np.ndarray, ax: Axes | None = None) -> Axes:
    """The embedding's norm at each frequency ``k``.

    Parameters
    ----------
    norms : numpy.ndarray
        ``((p - 1) / 2,)`` norms from :func:`~generativeaikit.interpretability.fourier_norms`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    n = np.asarray(norms, dtype=float)
    ax = plot_bars(n, [str(k) for k in range(1, len(n) + 1)], ax)
    ax.set_xlabel("frequency k")
    ax.set_ylabel("embedding norm")
    return ax


def plot_feature_geometry(W: np.ndarray, ax: Axes | None = None) -> Axes:
    """The columns of a ``(2, n)`` embedding as arrows from the origin.

    Parameters
    ----------
    W : numpy.ndarray
        ``(2, n)`` embedding, one column per feature: the transpose of a ``ToyModel`` weight.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Raises
    ------
    ValueError
        If ``W`` does not have two rows.
    """
    M = np.asarray(W, dtype=float)
    if M.ndim != 2 or M.shape[0] != 2:
        raise ValueError(f"need a (2, n) matrix, got shape {M.shape}")
    ax = _axes(ax)
    for i, (u, v) in enumerate(M.T):
        ax.annotate("", (u, v), (0, 0), arrowprops={"arrowstyle": "->", "color": _OBSERVED})
        ax.text(u * 1.1, v * 1.1, str(i), fontsize=7, ha="center", va="center")
    bound = 1.2 * max(float(np.abs(M).max()), 1e-9)
    ax.set_xlim(-bound, bound)
    ax.set_ylim(-bound, bound)
    ax.set_aspect("equal")
    return ax


def plot_patching(result: PatchingResult, ax: Axes | None = None) -> Axes:
    """Normalized patching effects: hook point against position.

    Parameters
    ----------
    result : PatchingResult
        Effects to draw, normalized to 0 (unpatched) and 1 (source run).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    T = result.effects.shape[1]
    ax = plot_heatmap(result.normalized, ax, [str(t) for t in range(T)], list(result.names))
    ax.set_xlabel("position")
    return ax


def plot_attribution_graph(graph: AttributionGraph, ax: Axes | None = None, top: int = 20) -> Axes:
    """The ``top`` strongest edges of an attribution graph, nodes placed by layer.

    Inputs sit at the bottom, the logit at the top, features and errors in between at the
    height of their layer and along their position; edge width is ``|weight|``.

    Parameters
    ----------
    graph : AttributionGraph
        The graph to draw.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.
    top : int, default 20
        Number of edges to draw.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    n_layers = 1 + max(
        (int(lab[1:].split("F")[0]) for lab in graph.labels if lab.startswith("L")), default=0
    )
    pos: list[tuple[float, float]] = []
    for label, kind in zip(graph.labels, graph.kinds, strict=True):
        if kind == "output":
            pos.append((-1.0, n_layers + 1.0))
            continue
        t = float(label.rsplit("@", 1)[1])
        if kind == "input":
            pos.append((t, 0.0))
        else:
            layer = int(label.split("L")[1].split("F")[0].split("@")[0])
            pos.append((t + (0.25 if kind == "error" else 0.0), layer + 1.0))
    A = graph.adjacency
    order = np.argsort(np.abs(A), axis=None)[::-1][:top]
    strong = [divmod(int(k), A.shape[1]) for k in order if A.flat[k] != 0]
    biggest = max((abs(A[i, j]) for i, j in strong), default=1.0)
    used = {i for i, _ in strong} | {j for _, j in strong}
    for i, j in strong:
        (x0, y0), (x1, y1) = pos[j], pos[i]
        colour = _OBSERVED if A[i, j] > 0 else _HIGHLIGHT
        ax.plot([x0, x1], [y0, y1], color=colour, lw=0.5 + 3 * abs(A[i, j]) / biggest, alpha=0.7)
    for k in sorted(used):
        x, y = pos[k]
        ax.plot(x, y, "o", color="black", ms=4)
        ax.text(x, y + 0.08, graph.labels[k], fontsize=6, ha="center")
    ax.set_xlabel("position")
    ax.set_ylabel("layer")
    return ax
