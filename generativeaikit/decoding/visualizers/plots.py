"""Plots for :mod:`generativeaikit.decoding`: each takes ``ax=None`` and returns the ``Axes``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from generativeaikit.decoding.core.base import (
    BeamSearchResult,
    BoolArray,
    FloatArray,
    IntArray,
    TokenIndex,
)

__all__: list[str] = [
    "plot_accepted",
    "plot_categorical",
    "plot_curves",
    "plot_hmm_decoding",
    "plot_hypotheses",
    "plot_token_mask",
    "plot_truncation",
    "plot_z_scores",
]

_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def plot_categorical(probs: FloatArray, samples: IntArray, ax: Axes | None = None) -> Axes:
    """Exact probabilities as bars and the empirical frequencies of ``samples`` as dots.

    Parameters
    ----------
    probs : numpy.ndarray
        ``(V,)`` probabilities.
    samples : numpy.ndarray
        Integer draws in ``0..V-1``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    V = len(probs)
    freq = np.bincount(samples, minlength=V)[:V] / max(len(samples), 1)
    ax.bar(np.arange(V), probs, color=_REFERENCE, label="exact")
    ax.plot(np.arange(V), freq, "o", color=_OBSERVED, label=f"{len(samples)} samples")
    ax.set_xlabel("token")
    ax.set_ylabel("probability")
    ax.legend()
    return ax


def plot_truncation(
    probs: FloatArray, kept: Mapping[str, BoolArray], ax: Axes | None = None
) -> Axes:
    """Probabilities sorted in decreasing order, with each method's kept set as a band.

    Parameters
    ----------
    probs : numpy.ndarray
        ``(V,)`` next-token probabilities.
    kept : mapping of str to ndarray
        Method name to the boolean mask of tokens it keeps.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    order = np.argsort(-probs, kind="stable")
    ax.bar(np.arange(len(probs)), probs[order], color=_REFERENCE)
    top = float(np.max(probs))
    for i, (name, mask) in enumerate(kept.items()):
        n = int(mask.sum())
        y = top * (1.05 + 0.08 * i)
        ax.plot([-0.4, n - 0.6], [y, y], lw=4, label=f"{name} ({n})")
    ax.set_xlabel("token rank")
    ax.set_ylabel("probability")
    ax.legend(fontsize="small")
    return ax


def plot_curves(
    x: FloatArray,
    curves: Mapping[str, FloatArray],
    xlabel: str,
    ylabel: str,
    ax: Axes | None = None,
) -> Axes:
    """One line per named curve against a shared ``x``.

    Parameters
    ----------
    x : numpy.ndarray
        ``(n,)`` horizontal coordinates.
    curves : mapping of str to ndarray
        Legend label to the ``(n,)`` values of its line.
    xlabel, ylabel : str
        Axis labels.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name, y in curves.items():
        ax.plot(x, y, "o-", label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    return ax


def plot_hmm_decoding(
    states: IntArray, decoded: IntArray, observations: IntArray, ax: Axes | None = None
) -> Axes:
    """True hidden states, a decoded path and the observations over time.

    Parameters
    ----------
    states, decoded, observations : numpy.ndarray
        ``(T,)`` integer sequences.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    t = np.arange(len(states))
    ax.step(t, states, where="mid", color=_REFERENCE, lw=3, label="true state")
    ax.step(t, decoded + 0.05, where="mid", color=_HIGHLIGHT, label="decoded")
    ax.scatter(t, -0.3 + 0.05 * observations, s=4, color=_OBSERVED, label="observation")
    ax.set_xlabel("time")
    ax.set_ylabel("state")
    ax.legend(loc="upper right", fontsize="small")
    return ax


def plot_hypotheses(result: BeamSearchResult, ax: Axes | None = None) -> Axes:
    """Each hypothesis's length against its log probability, coloured by group.

    Parameters
    ----------
    result : ~generativeaikit.decoding.core.base.BeamSearchResult
        The hypotheses to show; the best one is circled.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    sc = ax.scatter(result.lengths, result.log_probs, c=result.groups, cmap="tab10", vmin=0, vmax=9)
    ax.scatter(result.lengths[:1], result.log_probs[:1], s=150, facecolors="none", edgecolors="k")
    ax.set_xlabel("length")
    ax.set_ylabel("log probability")
    sc.set_label("hypothesis")
    return ax


def plot_accepted(accepted: IntArray, max_accepted: int, ax: Axes | None = None) -> Axes:
    """Histogram of tokens accepted per round or per verification call.

    Parameters
    ----------
    accepted : numpy.ndarray
        1-D array of counts, one per round.
    max_accepted : int
        The largest possible value.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    counts = np.bincount(accepted, minlength=max_accepted + 1)[: max_accepted + 1]
    ax.bar(np.arange(max_accepted + 1), counts / max(len(accepted), 1), color=_OBSERVED)
    ax.set_xlabel("tokens accepted")
    ax.set_ylabel("fraction of rounds")
    return ax


def plot_z_scores(
    plain: Sequence[float], marked: Sequence[float], threshold: float, ax: Axes | None = None
) -> Axes:
    """Histograms of detector z-scores on plain and watermarked text, with the threshold.

    Parameters
    ----------
    plain, marked : sequence of float
        One z-score per text, without and with the watermark.
    threshold : float
        The detection threshold, drawn as a dashed line.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.hist(plain, bins=20, color=_REFERENCE, label="plain")
    ax.hist(marked, bins=20, color=_OBSERVED, label="watermarked")
    ax.axvline(threshold, color=_HIGHLIGHT, ls="--", label=f"z = {threshold}")
    ax.set_xlabel("z-score")
    ax.set_ylabel("texts")
    ax.legend()
    return ax


def plot_token_mask(index: TokenIndex, tokens: Sequence[str], ax: Axes | None = None) -> Axes:
    """Which tokens each FSM state allows (dark), with accepting states marked.

    Parameters
    ----------
    index : ~generativeaikit.decoding.core.base.TokenIndex
        The index to show, one row per state.
    tokens : sequence of str
        The token strings, one per column.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.imshow(index.next_state >= 0, cmap="Blues", aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(len(tokens)), list(tokens))
    labels = [f"{s}*" if index.accepting[s] else str(s) for s in range(len(index.accepting))]
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xlabel("token")
    ax.set_ylabel("FSM state (* accepts)")
    return ax
