"""Plots for :mod:`generativeaikit.evaluation`: each takes ``ax=None`` and returns the ``Axes``."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from generativeaikit.evaluation.core.base import (
    EditAlignment,
    EloRatings,
    FloatArray,
    IntArray,
    MauveResult,
    PRDCurve,
    ReliabilityDiagram,
)

__all__: list[str] = [
    "plot_curves",
    "plot_edit_alignment",
    "plot_feature_scatter",
    "plot_mauve_curve",
    "plot_metric_bars",
    "plot_prd_curves",
    "plot_rating_recovery",
    "plot_rating_trajectories",
    "plot_reliability",
    "plot_score_histograms",
    "plot_similarity_matrix",
]

_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"
_OPS = {"=": "#16a34a", "S": "#f59e0b", "D": "#dc2626", "I": "#7c3aed"}
_NAMES = {"=": "match", "S": "substitution", "D": "deletion", "I": "insertion"}


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def plot_edit_alignment(
    alignment: EditAlignment,
    reference: Sequence[str],
    hypothesis: Sequence[str],
    ax: Axes | None = None,
) -> Axes:
    """Reference over hypothesis, one coloured column per edit operation.

    Parameters
    ----------
    alignment : EditAlignment
        Alignment from :func:`levenshtein`.
    reference : sequence of str
        The reference that was aligned.
    hypothesis : sequence of str
        The hypothesis that was aligned.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    i = j = 0
    for col, op in enumerate(alignment.operations):
        top = reference[i] if op != "I" else "—"
        bottom = hypothesis[j] if op != "D" else "—"
        i += op != "I"
        j += op != "D"
        ax.add_patch(Rectangle((col, 0), 0.95, 2, color=_OPS[op], alpha=0.25))
        ax.text(col + 0.47, 1.5, top, ha="center", va="center")
        ax.text(col + 0.47, 0.5, bottom, ha="center", va="center")
    for op, colour in _OPS.items():
        ax.plot([], [], "s", color=colour, alpha=0.5, label=_NAMES[op])
    ax.set(xlim=(0, len(alignment.operations)), ylim=(0, 2), xticks=[])
    ax.set_yticks([0.5, 1.5], ["hypothesis", "reference"])
    ax.set_title(f"edit distance {alignment.distance}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=4, frameon=False)
    return ax


def plot_curves(
    x: FloatArray,
    curves: dict[str, FloatArray],
    xlabel: str = "",
    ylabel: str = "",
    reference: float | None = None,
    ax: Axes | None = None,
) -> Axes:
    """One labelled line per entry of ``curves``, plus an optional dashed level.

    Parameters
    ----------
    x : numpy.ndarray
        ``(n,)`` horizontal positions.
    curves : dict of str to numpy.ndarray
        ``(n,)`` values of each line, keyed by its label.
    xlabel : str, optional
        Label of the horizontal axis.
    ylabel : str, optional
        Label of the vertical axis.
    reference : float, optional
        Height of the dashed line; none by default.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name, y in curves.items():
        ax.plot(x, y, marker="o", markersize=3, label=name)
    if reference is not None:
        ax.axhline(reference, color=_REFERENCE, linestyle="--")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if len(curves) > 1:
        ax.legend()
    return ax


def plot_metric_bars(
    names: Sequence[str],
    values: FloatArray,
    errors: FloatArray | None = None,
    highlight: str | None = None,
    xlabel: str = "",
    ax: Axes | None = None,
) -> Axes:
    """Horizontal bars, top to bottom in the given order, optionally with error bars.

    Parameters
    ----------
    names : sequence of str
        Label of each bar.
    values : numpy.ndarray
        ``(n,)`` bar lengths.
    errors : numpy.ndarray, optional
        ``(n,)`` half-lengths of the error bars; none by default.
    highlight : str, optional
        Name of the bar to draw in the accent colour.
    xlabel : str, optional
        Label of the horizontal axis.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    colours = [_HIGHLIGHT if n == highlight else _OBSERVED for n in names]
    ax.barh(list(names), values, xerr=errors, color=colours, capsize=3)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    return ax


def plot_reliability(diagram: ReliabilityDiagram, ax: Axes | None = None) -> Axes:
    """Accuracy against confidence per bin, with the diagonal of perfect calibration.

    Parameters
    ----------
    diagram : ReliabilityDiagram
        Bins from :func:`reliability_diagram`; empty ones are skipped.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    width = np.diff(diagram.edges)
    filled = diagram.counts > 0
    ax.bar(
        diagram.edges[:-1][filled],
        diagram.accuracy[filled],
        width=width[filled],
        align="edge",
        color=_OBSERVED,
        edgecolor="white",
        label="accuracy",
    )
    gap = diagram.confidence[filled] - diagram.accuracy[filled]
    ax.bar(
        diagram.edges[:-1][filled],
        gap,
        bottom=diagram.accuracy[filled],
        width=width[filled],
        align="edge",
        color=_HIGHLIGHT,
        alpha=0.3,
        label="gap",
    )
    ax.plot([0, 1], [0, 1], color=_REFERENCE, linestyle="--")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="confidence", ylabel="accuracy")
    ax.set_title(f"ECE = {diagram.ece:.3f}")
    ax.legend(loc="upper left")
    return ax


def plot_rating_trajectories(
    elo: EloRatings, names: Sequence[str] | None = None, ax: Axes | None = None
) -> Axes:
    """Each player's Elo rating after every game.

    Parameters
    ----------
    elo : EloRatings
        Ratings from :func:`elo_ratings`.
    names : sequence of str, optional
        Player names; ``player 0``, ``player 1`` and so on by default.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for p in range(elo.history.shape[1]):
        ax.plot(elo.history[:, p], label=names[p] if names else f"player {p}")
    ax.set(xlabel="game", ylabel="Elo rating")
    ax.legend(fontsize="small")
    return ax


def plot_rating_recovery(
    true: FloatArray,
    estimates: dict[str, FloatArray],
    lower: FloatArray | None = None,
    upper: FloatArray | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Estimated against true skill, with the identity line and optional intervals.

    Parameters
    ----------
    true : numpy.ndarray
        ``(n_players,)`` true skills.
    estimates : dict of str to numpy.ndarray
        ``(n_players,)`` estimates of each method, keyed by its label.
    lower : numpy.ndarray, optional
        ``(n_players,)`` lower interval ends for the first method.
    upper : numpy.ndarray, optional
        ``(n_players,)`` upper interval ends; drawn only if ``lower`` is given too.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name, est in estimates.items():
        ax.scatter(true, est, label=name, s=20)
    if lower is not None and upper is not None:
        first = next(iter(estimates.values()))
        ax.errorbar(true, first, yerr=[first - lower, upper - first], fmt="none", ecolor=_REFERENCE)
    lim = [float(np.min(true)), float(np.max(true))]
    ax.plot(lim, lim, color=_REFERENCE, linestyle="--")
    ax.set(xlabel="true skill", ylabel="estimate")
    ax.legend()
    return ax


def plot_feature_scatter(
    sets: dict[str, FloatArray], ax: Axes | None = None
) -> tuple[Axes, FloatArray]:
    """Project every set onto the top-2 principal axes of their union.

    Parameters
    ----------
    sets : dict of str to numpy.ndarray
        ``(n, d)`` features of each set, keyed by its label.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    tuple
        The axes drawn on and the ``(d, 2)`` projection matrix.
    """
    ax = _axes(ax)
    union = np.concatenate(list(sets.values()))
    mean = union.mean(0)
    _, _, vt = np.linalg.svd(union - mean, full_matrices=False)
    w = vt[:2].T
    for name, x in sets.items():
        z = (x - mean) @ w
        ax.scatter(z[:, 0], z[:, 1], s=6, alpha=0.5, label=name)
    ax.set(xlabel="PC 1", ylabel="PC 2")
    ax.legend()
    return ax, w


def plot_prd_curves(curves: dict[str, PRDCurve], ax: Axes | None = None) -> Axes:
    """Precision against recall for each model's PRD curve.

    Parameters
    ----------
    curves : dict of str to PRDCurve
        Curve of each model, keyed by its label.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name, c in curves.items():
        ax.plot(c.recall, c.precision, label=name)
    ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="recall β", ylabel="precision α")
    ax.legend()
    return ax


def plot_mauve_curve(results: dict[str, MauveResult], ax: Axes | None = None) -> Axes:
    """The divergence frontiers, with the MAUVE score (area) in each label.

    Parameters
    ----------
    results : dict of str to MauveResult
        Result of each model, keyed by its label.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name, r in results.items():
        (line,) = ax.plot(r.x, r.y, label=f"{name}: MAUVE {r.score:.3f}")
        ax.fill_between(r.x, r.y, alpha=0.1, color=line.get_color())
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel=r"$\exp(-c\,\mathrm{KL}(Q\|R_\lambda))$",
        ylabel=r"$\exp(-c\,\mathrm{KL}(P\|R_\lambda))$",
    )
    ax.legend()
    return ax


def plot_similarity_matrix(
    similarity: FloatArray,
    rows: Sequence[str],
    cols: Sequence[str],
    ax: Axes | None = None,
) -> Axes:
    """Heat map with each row's greedy match circled.

    Parameters
    ----------
    similarity : numpy.ndarray
        ``(rows, cols)`` similarities, shown on a scale from -1 to 1.
    rows : sequence of str
        Tokens down the side.
    cols : sequence of str
        Tokens along the bottom.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.imshow(similarity, cmap="Blues", vmin=-1, vmax=1)
    best = similarity.argmax(1)
    ax.scatter(best, np.arange(len(rows)), facecolors="none", edgecolors=_HIGHLIGHT, s=200)
    ax.set_xticks(range(len(cols)), list(cols), rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), list(rows))
    return ax


def plot_score_histograms(
    scores: FloatArray,
    labels: IntArray | Sequence[int],
    names: tuple[str, str] = ("unseen", "seen"),
    bins: int = 30,
    ax: Axes | None = None,
) -> Axes:
    """Overlaid histograms of a score for the two classes ``labels == 0`` and ``== 1``.

    Parameters
    ----------
    scores : numpy.ndarray
        ``(n,)`` scores.
    labels : numpy.ndarray of int
        ``(n,)`` classes, 0 or 1.
    names : tuple of str, optional
        Labels of classes 0 and 1; "unseen" and "seen" by default.
    bins : int, default 30
        Number of shared bins.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    lab = np.asarray(labels)
    edges = np.histogram_bin_edges(scores, bins)
    for value, name, colour in zip((0, 1), names, (_REFERENCE, _OBSERVED), strict=True):
        ax.hist(scores[lab == value], bins=edges.tolist(), alpha=0.6, color=colour, label=name)
    ax.set(xlabel="score", ylabel="passages")
    ax.legend()
    return ax
