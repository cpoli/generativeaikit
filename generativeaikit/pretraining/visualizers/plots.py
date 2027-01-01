"""Plots for :mod:`generativeaikit.pretraining`: each takes ``ax=None`` and returns the
``Axes``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from generativeaikit.pretraining.core.base import (
    IGNORE,
    DoReMiResult,
    FloatArray,
    MixedPrecisionResult,
    MupSweep,
    ObjectiveBatch,
)

__all__: list[str] = [
    "plot_curves",
    "plot_doremi_weights",
    "plot_extraction",
    "plot_loss_scale",
    "plot_mup_sweep",
    "plot_objective",
]


def _axes(ax: Axes | None) -> Axes:
    return plt.subplots()[1] if ax is None else ax


def _smooth(values: FloatArray, window: int) -> FloatArray:
    if window <= 1 or len(values) < window:
        return np.asarray(values, dtype=float)
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_curves(
    curves: Mapping[str, FloatArray],
    ax: Axes | None = None,
    smooth: int = 1,
    xlabel: str = "step",
    ylabel: str = "loss",
    log: bool = False,
) -> Axes:
    """One labelled line per entry, such as losses or learning-rate schedules.

    Parameters
    ----------
    curves : mapping of str to numpy.ndarray
    ax : matplotlib.axes.Axes, optional
    smooth : int
        Width of a moving average (1 = raw values).
    xlabel, ylabel : str
    log : bool
        Logarithmic y axis.

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    for name, values in curves.items():
        y = _smooth(np.asarray(values, dtype=float), smooth)
        ax.plot(np.arange(len(y)) + (len(values) - len(y)), y, label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.legend(fontsize=8)
    return ax


def plot_objective(batch: ObjectiveBatch, ax: Axes | None = None, row: int = 0) -> Axes:
    """Inputs and prediction targets of one row: which positions carry a loss.

    Parameters
    ----------
    batch : ObjectiveBatch
    ax : matplotlib.axes.Axes, optional
    row : int
        Row of the batch to draw.

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    targets = batch.targets[row] if batch.targets.ndim == 2 else batch.targets[row, :, 0]
    grid = np.stack([np.ones(len(targets)), targets != IGNORE]).astype(float)
    if batch.replaced is not None:
        grid[0] = 1 + batch.replaced[row]
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=2, aspect="auto")
    ax.set_yticks([0, 1], ["input", "loss"])
    ax.set_xlabel("position")
    return ax


def plot_loss_scale(result: MixedPrecisionResult, ax: Axes | None = None) -> Axes:
    """The loss scale (log axis) with skipped steps marked.

    Parameters
    ----------
    result : MixedPrecisionResult
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    steps = np.arange(len(result.scales))
    ax.plot(steps, result.scales, color="#2563eb", label="loss scale")
    ax.scatter(
        steps[result.skipped],
        result.scales[result.skipped],
        color="#dc2626",
        s=12,
        label="skipped (overflow)",
        zorder=3,
    )
    ax.set_yscale("log", base=2)
    ax.set_xlabel("step")
    ax.set_ylabel("scale")
    ax.legend(fontsize=8)
    return ax


def plot_mup_sweep(sweep: MupSweep, ax: Axes | None = None) -> Axes:
    """Loss against learning rate, one line per width, with each optimum marked.

    Parameters
    ----------
    sweep : MupSweep
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(sweep.widths)))
    for width, losses, color in zip(sweep.widths, sweep.losses, colors, strict=True):
        shown = np.where(np.isfinite(losses), losses, np.nan)
        ax.plot(sweep.lrs, shown, "o-", color=color, ms=3, label=f"width {width}")
        best = int(np.argmin(losses))
        ax.plot(sweep.lrs[best], losses[best], "*", color=color, ms=12)
    ax.set_xscale("log")
    ax.set_xlabel("learning rate")
    ax.set_ylabel("training loss")
    ax.set_title(sweep.parametrization.upper().replace("MUP", "μP"))
    ax.legend(fontsize=8)
    return ax


def plot_extraction(
    copies: Sequence[int], rates: Mapping[str, FloatArray], ax: Axes | None = None
) -> Axes:
    """Extraction rate against the number of copies in the training data.

    Parameters
    ----------
    copies : sequence of int
    rates : mapping of str to numpy.ndarray
        One rate per entry of ``copies`` for each labelled condition.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    for name, values in rates.items():
        ax.plot(copies, values, "o-", label=name)
    ax.set_xscale("log", base=2)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("copies in the training data")
    ax.set_ylabel("verbatim extraction rate")
    ax.legend(fontsize=8)
    return ax


def plot_doremi_weights(result: DoReMiResult, ax: Axes | None = None) -> Axes:
    """The domain weights over DoReMi's proxy run, stacked.

    Parameters
    ----------
    result : DoReMiResult
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _axes(ax)
    steps = np.arange(len(result.weights))
    ax.stackplot(steps, result.weights.T, labels=result.domains, alpha=0.85)
    ax.set_ylim(0, 1)
    ax.set_xlabel("proxy step")
    ax.set_ylabel("domain weight")
    ax.legend(fontsize=8, loc="upper right")
    return ax
