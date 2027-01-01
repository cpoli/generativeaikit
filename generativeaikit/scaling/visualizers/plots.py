"""Plots for :mod:`generativeaikit.scaling`: each takes ``ax=None`` and returns the
``Axes``."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes

from generativeaikit.scaling.core.base import (
    ChinchillaBootstrap,
    DoubleDescentCurve,
    FloatArray,
    GrokkingRun,
    IsoFlopFit,
    LearningCurve,
    Sweep,
)

__all__: list[str] = [
    "plot_bootstrap",
    "plot_double_descent",
    "plot_grokking",
    "plot_isoflop",
    "plot_learning_curve",
    "plot_power_law",
    "plot_series",
]

_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def plot_power_law(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    ax: Axes | None = None,
    predict: Callable[[FloatArray], FloatArray] | None = None,
    label: str = "",
    xlabel: str = "",
    ylabel: str = "loss",
    title: str = "",
    colour: str = _OBSERVED,
) -> Axes:
    """Measured points on log-log axes, with an optional fitted curve ``predict(x)``.

    Parameters
    ----------
    x, y : array_like
        ``(n,)`` measured points, positive.
    ax : matplotlib.axes.Axes, optional
    predict : callable, optional
        Fitted curve, called with ``(100,)`` values spanning the range of ``x``.
    label : str
        Legend entry of the points; no legend if empty.
    xlabel, ylabel, title : str
        Axis labels and title.
    colour : str
        Matplotlib colour of the points and the curve.

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    xs, ys = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ax.loglog(xs, ys, "o", c=colour, label=label or None)
    if predict is not None:
        grid = np.geomspace(float(np.min(xs)), float(np.max(xs)), 100)
        ax.loglog(grid, predict(grid), "--", c=colour, alpha=0.7)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    if label:
        ax.legend()
    return ax


def plot_isoflop(
    sweep: Sweep,
    ax: Axes | None = None,
    fit: IsoFlopFit | None = None,
    title: str = "",
) -> Axes:
    """Loss against parameters, one curve per compute budget, with the fitted minima.

    Parameters
    ----------
    sweep : Sweep
        Runs to plot, grouped by ``sweep.budget``.
    ax : matplotlib.axes.Axes, optional
    fit : IsoFlopFit, optional
        Fitted minima to mark with stars.
    title : str

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    budgets = np.unique(sweep.budget)
    colours = plt.get_cmap("viridis")(np.linspace(0.1, 0.9, budgets.size))
    for C, colour in zip(budgets, colours, strict=True):
        on = sweep.budget == C
        order = np.argsort(sweep.params[on])
        ax.semilogx(
            sweep.params[on][order], sweep.loss[on][order], "o-", c=colour, label=f"{C:.0e}"
        )
    if fit is not None:
        ax.semilogx(fit.N_opt, fit.loss_opt, "*", c=_HIGHLIGHT, ms=12, label="minimum")
    ax.set(xlabel="non-embedding parameters N", ylabel="validation loss", title=title)
    ax.legend(title="FLOPs", fontsize="small")
    return ax


def plot_learning_curve(
    curve: LearningCurve, ax: Axes | None = None, title: str = "", log: bool = True
) -> Axes:
    """Training and test error against training-set size, with the theory if known.

    Parameters
    ----------
    curve : LearningCurve
        Errors at each training-set size.
    ax : matplotlib.axes.Axes, optional
    title : str
    log : bool
        Logarithmic x and y axes.

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    ax.plot(curve.sizes, curve.test_error, "o-", c=_OBSERVED, label="test")
    ax.plot(curve.sizes, curve.train_error, "s-", c=_REFERENCE, label="train")
    if curve.theory is not None:
        ax.plot(curve.sizes, curve.theory, "--", c=_HIGHLIGHT, label="theory")
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set(xlabel="training examples", ylabel="error", title=title)
    ax.legend()
    return ax


def plot_double_descent(curve: DoubleDescentCurve, ax: Axes | None = None, title: str = "") -> Axes:
    """Test and training error against the number of features, marking ``p = n``.

    Parameters
    ----------
    curve : DoubleDescentCurve
        Errors at each feature count. Training errors below ``1e-12`` are drawn there.
    ax : matplotlib.axes.Axes, optional
    title : str

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    ax.loglog(curve.features, curve.test_error, "o-", c=_OBSERVED, label="test")
    ax.loglog(
        curve.features, np.maximum(curve.train_error, 1e-12), "s-", c=_REFERENCE, label="train"
    )
    ax.axvline(curve.n_train, c=_HIGHLIGHT, ls=":", label="p = n")
    ax.set(xlabel="random features p", ylabel="mean squared error", title=title)
    ax.legend()
    return ax


def plot_grokking(
    run: GrokkingRun, ax: Axes | None = None, title: str = "", label: str = ""
) -> Axes:
    """Training and validation accuracy against step on a log axis.

    Parameters
    ----------
    run : GrokkingRun
        Accuracies to plot; step 0 is drawn at 1.
    ax : matplotlib.axes.Axes, optional
    title : str
    label : str
        Prefix of the legend entries, to tell several runs on the same axes apart.

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    steps = np.maximum(run.steps, 1)
    prefix = f"{label} " if label else ""
    ax.semilogx(steps, run.train_acc, c=_REFERENCE, label=f"{prefix}train")
    ax.semilogx(steps, run.val_acc, c=_OBSERVED, label=f"{prefix}validation")
    ax.set(xlabel="step", ylabel="accuracy", ylim=(-0.02, 1.02), title=title)
    ax.legend()
    return ax


def plot_series(
    x: npt.ArrayLike,
    series: Mapping[str, npt.ArrayLike],
    ax: Axes | None = None,
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    logx: bool = True,
) -> Axes:
    """Several named curves over a shared x axis (log by default).

    Parameters
    ----------
    x : array_like
        ``(n,)`` shared x values.
    series : mapping of str to array_like
        Label to ``(n,)`` y values.
    ax : matplotlib.axes.Axes, optional
    xlabel, ylabel, title : str
        Axis labels and title.
    logx : bool
        Logarithmic x axis.

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    xs = np.asarray(x, dtype=np.float64)
    colours = plt.get_cmap("tab10")(np.arange(len(series)) % 10)
    for (name, y), colour in zip(series.items(), colours, strict=True):
        ax.plot(xs, np.asarray(y, dtype=np.float64), "o-", c=colour, label=name)
    if logx:
        ax.set_xscale("log")
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.legend()
    return ax


def plot_bootstrap(
    boot: ChinchillaBootstrap,
    name: str = "a",
    ax: Axes | None = None,
    level: float = 0.8,
    reference: float | None = None,
    title: str = "",
) -> Axes:
    """Histogram of one bootstrapped quantity with its percentile interval.

    Parameters
    ----------
    boot : ChinchillaBootstrap
        Resampled fits.
    name : str
        Quantity to plot, as in :meth:`ChinchillaBootstrap.values`.
    ax : matplotlib.axes.Axes, optional
    level : float
        Fraction of the fits inside the shaded interval, in ``(0, 1)``.
    reference : float, optional
        Value to mark with a dashed line, such as a published one.
    title : str

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    values = boot.values(name)
    lo, hi = boot.interval(name, level)
    ax.hist(values, bins=min(20, max(5, values.size // 3)), color=_OBSERVED, alpha=0.6)
    ax.axvspan(lo, hi, color=_OBSERVED, alpha=0.15, label=f"{level:.0%} interval")
    ax.axvline(_value(boot, name), c="k", label="full fit")
    if reference is not None:
        ax.axvline(reference, c=_HIGHLIGHT, ls="--", label="reference")
    ax.set(xlabel=name, ylabel="bootstrap fits", title=title)
    ax.legend()
    return ax


def _value(boot: ChinchillaBootstrap, name: str) -> float:
    full = ChinchillaBootstrap(boot.fit, np.asarray([boot.fit.params]))
    return float(full.values(name)[0])
