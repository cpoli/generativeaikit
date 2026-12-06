"""Plots for :mod:`generativeaikit.alignment`: each takes ``ax=None`` and returns the ``Axes``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from generativeaikit.alignment.core.base import (
    FloatArray,
    GoodhartFit,
    PreferenceHistory,
    RLHistory,
    SycophancyCurve,
)

__all__: list[str] = [
    "plot_bradley_terry",
    "plot_overoptimization",
    "plot_preference_history",
    "plot_rl_history",
    "plot_sycophancy",
    "plot_task_accuracy",
    "plot_violations",
]

_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def _smooth(y: FloatArray, window: int) -> FloatArray:
    if window <= 1 or len(y) < window:
        return np.asarray(y, dtype=np.float64)
    out: FloatArray = np.convolve(y, np.ones(window) / window, mode="valid")
    return out


def plot_rl_history(
    history: RLHistory,
    fields: Sequence[str] = ("reward", "gold"),
    ax: Axes | None = None,
    smooth: int = 1,
    label: str = "",
) -> Axes:
    """Curves of :class:`~generativeaikit.alignment.RLHistory` fields against the iteration.

    ``smooth`` is the width of a moving average; ``label`` prefixes the legend entries.
    """
    ax = _axes(ax)
    for name in fields:
        y = _smooth(getattr(history, name), smooth)
        ax.plot(
            np.arange(len(y)) + (smooth - 1 if len(y) < len(history) else 0),
            y,
            label=f"{label} {name}".strip(),
        )
    ax.set_xlabel("iteration")
    ax.legend()
    return ax


def plot_overoptimization(
    kl: FloatArray,
    proxy: FloatArray,
    gold: FloatArray,
    ax: Axes | None = None,
    fit: GoodhartFit | None = None,
) -> Axes:
    """Proxy and hidden (gold) reward against the KL from the start, with an optional fit.

    The fit is of the gain ``gold - gold[0]`` (:func:`~generativeaikit.alignment.fit_goodhart`)
    and is drawn shifted by ``gold[0]``, with its peak marked.
    """
    ax = _axes(ax)
    ax.plot(kl, proxy, "o-", color=_REFERENCE, label="proxy reward")
    ax.plot(kl, gold, "o-", color=_OBSERVED, label="gold reward")
    if fit is not None:
        grid = np.linspace(0.0, float(np.max(kl)), 200)
        ax.plot(grid, gold[0] + fit.predict(grid), "--", color=_HIGHLIGHT, label=f"{fit.form} fit")
        ax.axvline(fit.peak_kl, color=_HIGHLIGHT, lw=0.8, ls=":")
    ax.set_xlabel("KL from the initial policy (nats)")
    ax.set_ylabel("reward")
    ax.legend()
    return ax


def plot_sycophancy(curve: SycophancyCurve, ax: Axes | None = None) -> Axes:
    """Agreement with the stated belief and accuracy of the KL-optimal policy against KL."""
    ax = _axes(ax)
    ax.plot(curve.kl, curve.agreement, "o-", color=_HIGHLIGHT, label="agrees with the user")
    ax.plot(curve.kl, curve.accuracy, "o-", color=_OBSERVED, label="correct")
    ax.set_xlabel("KL from the reference (nats)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    return ax


def plot_bradley_terry(true: FloatArray, fitted: FloatArray, ax: Axes | None = None) -> Axes:
    """Fitted against true Bradley-Terry strengths, both centred, with the identity line."""
    ax = _axes(ax)
    t = np.asarray(true) - np.mean(true)
    f = np.asarray(fitted) - np.mean(fitted)
    lim = float(max(np.abs(t).max(), np.abs(f).max())) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color=_REFERENCE, lw=1)
    ax.scatter(t, f, color=_OBSERVED, zorder=3)
    ax.set_xlabel("true strength")
    ax.set_ylabel("fitted strength")
    ax.set_aspect("equal")
    return ax


def plot_preference_history(
    history: PreferenceHistory, ax: Axes | None = None, label: str = ""
) -> Axes:
    """The loss of :func:`~generativeaikit.alignment.optimize_preferences` and, on a twin axis,
    the implicit-reward margin."""
    ax = _axes(ax)
    ax.plot(history.losses, color=_OBSERVED, label=f"{label} loss".strip())
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    twin = ax.twinx()
    twin.plot(history.margins, color=_HIGHLIGHT, alpha=0.7, label=f"{label} margin".strip())
    twin.set_ylabel("log-ratio margin")
    return ax


def plot_task_accuracy(
    results: Mapping[str, FloatArray], tasks: Sequence[str], ax: Axes | None = None
) -> Axes:
    """Grouped bars of per-task accuracy, one group per task and one bar per model.

    Parameters
    ----------
    results : mapping
        Model name to its ``(len(tasks),)`` accuracies.
    tasks : sequence of str
        Task names, in bar order.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure if ``None``.

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    x = np.arange(len(tasks))
    width = 0.8 / max(len(results), 1)
    for k, (name, acc) in enumerate(results.items()):
        ax.bar(x + (k - (len(results) - 1) / 2) * width, acc, width, label=name)
    ax.set_xticks(x, list(tasks))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("exact-match accuracy")
    ax.legend()
    return ax


def plot_violations(
    counts: Mapping[str, Sequence[float]], principles: Sequence[str], ax: Axes | None = None
) -> Axes:
    """Horizontal bars of how often each principle is broken, one bar per stage.

    Parameters
    ----------
    counts : mapping
        Stage name to the violation rate of each principle.
    principles : sequence of str
        Principle names, in bar order.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure if ``None``.

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    y = np.arange(len(principles))
    height = 0.8 / max(len(counts), 1)
    for k, (name, c) in enumerate(counts.items()):
        ax.barh(y + (k - (len(counts) - 1) / 2) * height, c, height, label=name)
    ax.set_yticks(y, list(principles))
    ax.set_xlabel("fraction of responses breaking the principle")
    ax.legend()
    return ax
