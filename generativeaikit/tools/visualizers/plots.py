"""Plots for :mod:`generativeaikit.tools`: each takes ``ax=None`` and returns the ``Axes``."""

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes

from generativeaikit.tools.core.base import (
    DebateResult,
    DiffusionResult,
    InterpolationCurve,
    PositionCurve,
    ReflexionResult,
    ToolCallFilter,
)

__all__: list[str] = [
    "plot_call_gain",
    "plot_debate",
    "plot_diffusion",
    "plot_heatmap",
    "plot_interpolation",
    "plot_position_curves",
    "plot_rates",
    "plot_recall_at_k",
    "plot_recall_cost",
    "plot_solved_by",
]

_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def plot_recall_at_k(
    ks: npt.ArrayLike, curves: Mapping[str, npt.ArrayLike], ax: Axes | None = None
) -> Axes:
    """Recall (or success) at each cut-off ``k``, one line per method."""
    ax = _axes(ax)
    k = np.asarray(ks)
    for name, y in curves.items():
        ax.plot(k, np.asarray(y), marker="o", label=name)
    ax.set_xscale("log")
    ax.set_xlabel("k")
    ax.set_ylabel("recall@k")
    ax.set_ylim(0, 1.05)
    ax.legend()
    return ax


def plot_recall_cost(
    points: Mapping[str, tuple[npt.ArrayLike, npt.ArrayLike]],
    total: int | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Recall against the number of distances computed, one line per index.

    ``points[name] = (cost, recall)``; ``total`` marks the brute-force cost.
    """
    ax = _axes(ax)
    for name, (cost, recall) in points.items():
        ax.plot(np.asarray(cost), np.asarray(recall), marker="o", label=name)
    if total is not None:
        ax.axvline(total, color=_REFERENCE, ls="--", label="brute force")
    ax.set_xscale("log")
    ax.set_xlabel("distances computed per query")
    ax.set_ylabel("recall@10")
    ax.legend()
    return ax


def plot_interpolation(curve: InterpolationCurve, label: str = "", ax: Axes | None = None) -> Axes:
    """Perplexity against the mixture weight, with the best weight marked."""
    ax = _axes(ax)
    ax.plot(curve.lambdas, curve.perplexity, color=_OBSERVED, marker="o", label=label or None)
    lam, ppl = curve.best
    ax.axhline(curve.perplexity[0], color=_REFERENCE, ls="--", label="LM alone")
    ax.plot([lam], [ppl], "*", color=_HIGHLIGHT, ms=14, label=f"best: {ppl:.2f}")
    ax.set_xlabel(r"mixture weight $\lambda$")
    ax.set_ylabel("perplexity")
    ax.legend()
    return ax


def plot_position_curves(curves: Mapping[str, PositionCurve], ax: Axes | None = None) -> Axes:
    """Accuracy against the position of the relevant item, one line per setting."""
    ax = _axes(ax)
    for name, c in curves.items():
        ax.plot(c.positions, c.accuracy, marker="o", label=name)
    ax.set_xlabel("position of the relevant pair")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend()
    return ax


def plot_solved_by(results: Mapping[str, ReflexionResult], ax: Axes | None = None) -> Axes:
    """Fraction of tasks solved by each trial, one line per memory setting."""
    ax = _axes(ax)
    for name, r in results.items():
        y = r.solved_by
        ax.plot(np.arange(1, len(y) + 1), y, marker="o", label=name)
    ax.set_xlabel("trial")
    ax.set_ylabel("tasks solved so far")
    ax.legend()
    return ax


def plot_debate(results: Mapping[str, DebateResult], ax: Axes | None = None) -> Axes:
    """Mean agent accuracy (solid) and majority-vote accuracy (dashed) per round."""
    ax = _axes(ax)
    for name, r in results.items():
        rounds = np.arange(len(r.accuracy))
        (line,) = ax.plot(rounds, r.accuracy, marker="o", label=f"{name}: agents")
        ax.plot(rounds, r.majority_accuracy, ls="--", color=line.get_color(), label=f"{name}: vote")
    ax.set_xlabel("debate round")
    ax.set_ylabel("accuracy")
    ax.legend()
    return ax


def plot_diffusion(results: Mapping[str, DiffusionResult], ax: Axes | None = None) -> Axes:
    """Fraction of agents that remember the news after each step."""
    ax = _axes(ax)
    for name, r in results.items():
        ax.plot(np.arange(len(r.aware)), r.aware, label=f"{name} (attended {r.attended:.2f})")
    ax.set_xlabel("step")
    ax.set_ylabel("agents holding the news")
    ax.set_ylim(0, 1.05)
    ax.legend()
    return ax


def plot_call_gain(filt: ToolCallFilter, tau: float | None = None, ax: Axes | None = None) -> Axes:
    """Mean Toolformer gain by insertion offset from each text's first candidate."""
    ax = _axes(ax)
    first = {int(e): int(p) for e, p in zip(filt.example[::-1], filt.position[::-1], strict=False)}
    offset = filt.position - np.array([first[int(e)] for e in filt.example])
    offs = np.unique(offset)
    mean = np.array([filt.gain[offset == o].mean() for o in offs])
    ax.bar(offs, mean, color=_OBSERVED)
    if tau is not None:
        ax.axhline(tau, color=_HIGHLIGHT, ls="--", label=rf"$\tau = {tau:g}$")
        ax.legend()
    ax.set_xlabel("call inserted this many characters after the argument")
    ax.set_ylabel(r"mean gain $L^- - L^+$")
    return ax


def plot_rates(
    rates: Mapping[str, float], ylabel: str = "task success", ax: Axes | None = None
) -> Axes:
    """One bar per method, labelled with its value."""
    ax = _axes(ax)
    names = list(rates)
    bars = ax.bar(names, [rates[n] for n in names], color=_OBSERVED)
    ax.bar_label(bars, fmt="%.2f")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.1)
    return ax


def plot_heatmap(
    matrix: npt.ArrayLike,
    xlabels: Sequence[str] | None = None,
    ylabels: Sequence[str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """A matrix as an image (attention weights, token-level similarities)."""
    ax = _axes(ax)
    m = np.asarray(matrix)
    ax.imshow(m, cmap="Blues", aspect="auto")
    if xlabels is not None:
        ax.set_xticks(range(m.shape[1]), list(xlabels), rotation=90)
    if ylabels is not None:
        ax.set_yticks(range(m.shape[0]), list(ylabels))
    return ax
