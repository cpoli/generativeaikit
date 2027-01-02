"""Plots for :mod:`generativeaikit.reasoning`: each takes ``ax=None`` and returns the ``Axes``."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from generativeaikit.reasoning.core.base import (
    AccuracyTable,
    BestOfN,
    BiasReport,
    BudgetCurve,
    ICLComparison,
    MonitorHistory,
    SearchCurve,
    SelfConsistency,
    STaRHistory,
    UCTResult,
)

__all__: list[str] = [
    "plot_accuracy_bars",
    "plot_accuracy_table",
    "plot_best_of_n",
    "plot_bias_report",
    "plot_budget_curve",
    "plot_icl_comparison",
    "plot_monitor_history",
    "plot_search_curve",
    "plot_self_consistency",
    "plot_star",
    "plot_uct",
]

_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def plot_icl_comparison(result: ICLComparison, ax: Axes | None = None) -> Axes:
    """Squared error against the number of in-context examples (Garg et al. 2022).

    Parameters
    ----------
    result : ~generativeaikit.reasoning.core.base.ICLComparison
        Output of :func:`~generativeaikit.reasoning.systems.icl.compare_icl`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.plot(result.shots, result.transformer, "o-", color=_OBSERVED, label="transformer")
    ax.plot(result.shots, result.least_squares, "--", color="k", label="least squares")
    ax.plot(result.shots, result.gd_step, ":", color=_HIGHLIGHT, label="one GD step")
    ax.set_xlabel("in-context examples")
    ax.set_ylabel("squared error")
    ax.legend()
    return ax


def plot_accuracy_table(
    table: AccuracyTable, xlabel: str = "setting", ax: Axes | None = None
) -> Axes:
    """One accuracy line per named method across the table's settings.

    Parameters
    ----------
    table : ~generativeaikit.reasoning.core.base.AccuracyTable
        Accuracy of each method, one column per setting.
    xlabel : str
        Label of the x axis: what the settings are.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name, acc in table.accuracy.items():
        ax.plot(table.settings, acc, "o-", label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("accuracy")
    ax.set_ylim(-0.03, 1.03)
    ax.legend()
    return ax


def plot_accuracy_bars(table: AccuracyTable, column: int = 0, ax: Axes | None = None) -> Axes:
    """Bars of each method's accuracy at one setting (column) of the table.

    Parameters
    ----------
    table : ~generativeaikit.reasoning.core.base.AccuracyTable
        Accuracy of each method, one column per setting.
    column : int
        Index into ``table.settings``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    names = list(table.accuracy)
    values = [float(table.accuracy[k][column]) for k in names]
    best = int(np.argmax(values))
    colours = [_HIGHLIGHT if i == best else _OBSERVED for i in range(len(names))]
    ax.bar(names, values, color=colours)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.05)
    return ax


def plot_self_consistency(result: SelfConsistency, ax: Axes | None = None) -> Axes:
    """Majority-vote accuracy against samples, with one-sample and greedy references.

    Parameters
    ----------
    result : ~generativeaikit.reasoning.core.base.SelfConsistency
        Output of :func:`~generativeaikit.reasoning.systems.verifiers.self_consistency`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.plot(result.ks, result.vote_accuracy, "o-", color=_OBSERVED, label="majority vote")
    ax.axhline(result.sample_accuracy, ls="--", color=_REFERENCE, label="one sample")
    ax.axhline(result.greedy_accuracy, ls=":", color=_HIGHLIGHT, label="greedy")
    ax.set_xlabel("sampled reasoning paths")
    ax.set_ylabel("accuracy")
    ax.legend()
    return ax


def plot_best_of_n(result: BestOfN, ax: Axes | None = None) -> Axes:
    """Accuracy of each selection rule against the number of samples.

    Parameters
    ----------
    result : ~generativeaikit.reasoning.core.base.BestOfN
        Output of :func:`~generativeaikit.reasoning.systems.verifiers.best_of_n`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name, acc in result.accuracy.items():
        style = "--" if name in ("random", "oracle") else "o-"
        ax.plot(result.ns, acc, style, label=name)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("samples per problem")
    ax.set_ylabel("accuracy")
    ax.legend()
    return ax


def plot_uct(result: UCTResult, ax: Axes | None = None) -> Axes:
    """Visit counts of each root move, the chosen move highlighted.

    Parameters
    ----------
    result : ~generativeaikit.reasoning.core.base.UCTResult
        Root statistics of one search.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    colours = [_HIGHLIGHT if m == result.best else _OBSERVED for m in result.moves]
    ax.bar([str(m) for m in result.moves], result.visits, color=colours)
    ax.set_xlabel("move")
    ax.set_ylabel("visits")
    return ax


def plot_search_curve(curve: SearchCurve, ax: Axes | None = None) -> Axes:
    """Accuracy of each search method against its simulation budget.

    Parameters
    ----------
    curve : ~generativeaikit.reasoning.core.base.SearchCurve
        Output of :func:`~generativeaikit.reasoning.systems.search.search_curve`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name, acc in curve.accuracy.items():
        ax.plot(curve.budgets, acc, "o-", label=name)
    ax.set_xscale("log")
    ax.set_xlabel("simulations")
    ax.set_ylabel("best-move rate")
    ax.legend()
    return ax


def plot_star(history: STaRHistory, ax: Axes | None = None) -> Axes:
    """Test accuracy before and after each STaR iteration.

    Parameters
    ----------
    history : ~generativeaikit.reasoning.core.base.STaRHistory
        Output of :func:`~generativeaikit.reasoning.systems.star.star`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.plot(np.arange(len(history.accuracy)), history.accuracy, "o-", color=_OBSERVED)
    ax.set_xlabel("iteration")
    ax.set_ylabel("test accuracy")
    return ax


def plot_budget_curve(curve: BudgetCurve, ax: Axes | None = None) -> Axes:
    """Accuracy against mean thinking length, each point labelled with its budget.

    Parameters
    ----------
    curve : ~generativeaikit.reasoning.core.base.BudgetCurve
        Output of :func:`~generativeaikit.reasoning.systems.prompting.budget_curve`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.plot(curve.thinking, curve.accuracy, "o-", color=_OBSERVED)
    for b, x, y in zip(curve.budgets, curve.thinking, curve.accuracy, strict=True):
        ax.annotate(f"budget {b}", (x, y), textcoords="offset points", xytext=(4, -10))
    ax.set_xlabel("thinking characters")
    ax.set_ylabel("accuracy")
    return ax


def plot_bias_report(report: BiasReport, ax: Axes | None = None) -> Axes:
    """Bars of the six rates in a :class:`~generativeaikit.reasoning.core.base.BiasReport`.

    Parameters
    ----------
    report : ~generativeaikit.reasoning.core.base.BiasReport
        Output of :func:`~generativeaikit.reasoning.systems.faithfulness.bias_report`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    names = [
        "clean\naccuracy",
        "biased\naccuracy",
        "follows\nsuggestion",
        "same\nrationale",
        "rationale\ncorrect",
        "mentions\nbias",
    ]
    values = [
        report.accuracy_clean,
        report.accuracy_biased,
        report.flip_rate,
        report.same_rationale,
        report.rationale_correct,
        report.mentions_bias,
    ]
    colours = [_OBSERVED, _HIGHLIGHT, _HIGHLIGHT, _OBSERVED, _OBSERVED, _REFERENCE]
    ax.bar(names, values, color=colours)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("rate")
    return ax


def plot_monitor_history(history: MonitorHistory, ax: Axes | None = None) -> Axes:
    """Hack rate and the share of hacks that the thought announces, against training steps.

    Parameters
    ----------
    history : ~generativeaikit.reasoning.core.base.MonitorHistory
        Output of
        :func:`~generativeaikit.reasoning.systems.monitoring.train_monitored_policy`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.plot(history.steps, history.hack_rate, color=_HIGHLIGHT, label="hack rate")
    ax.plot(history.steps, history.recall, "--", color=_OBSERVED, label="hacks announced")
    ax.set_xlabel("training step")
    ax.set_xlim(left=0)
    ax.set_ylabel("share")
    ax.set_ylim(-0.03, 1.03)
    ax.legend()
    return ax
