"""Plots for :mod:`generativeaikit.ngrams`: each takes ``ax=None`` and returns the ``Axes``."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from generativeaikit.ngrams.core.base import (
    Collocations,
    EntropyBounds,
    FloatArray,
    GoodTuringEstimate,
    InfiniGramResult,
    MarkovChain,
    PitmanYorResult,
    SmoothingComparison,
    ZipfFit,
)

__all__: list[str] = [
    "plot_collocations",
    "plot_curve",
    "plot_effective_n",
    "plot_entropies",
    "plot_good_turing",
    "plot_hyperparameters",
    "plot_perplexities",
    "plot_rank_frequency",
    "plot_smoothing_comparison",
    "plot_transitions",
]


_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def plot_smoothing_comparison(comparison: SmoothingComparison, ax: Axes | None = None) -> Axes:
    """Validation perplexity against training size, one line per smoothing method.

    Parameters
    ----------
    comparison : ~generativeaikit.ngrams.core.base.SmoothingComparison
        The perplexities, from ``compare_smoothing``.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for name, row in zip(comparison.methods, comparison.perplexity, strict=True):
        ax.plot(comparison.train_sizes, row, marker="o", label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training tokens")
    ax.set_ylabel("validation perplexity")
    ax.legend(fontsize=8)
    return ax


def plot_perplexities(
    names: Sequence[str],
    values: Sequence[float] | FloatArray,
    ax: Axes | None = None,
    highlight: str | None = None,
) -> Axes:
    """Horizontal bars of perplexity per model, ``highlight`` in red.

    Parameters
    ----------
    names : sequence of str
        One label per bar, top to bottom.
    values : sequence of float
        One perplexity per name.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.
    highlight : str, optional
        The name of the bar to draw in red.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    colors = [_HIGHLIGHT if n == highlight else _OBSERVED for n in names]
    ax.barh(list(names), list(values), color=colors)
    for i, v in enumerate(values):
        ax.text(v, i, f" {v:.1f}", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("perplexity")
    return ax


def plot_curve(
    values: FloatArray,
    ax: Axes | None = None,
    label: str | None = None,
    xlabel: str = "step",
    ylabel: str = "loss",
) -> Axes:
    """A single curve such as a training loss; call again on the same ``ax`` to overlay.

    Parameters
    ----------
    values : numpy.ndarray
        The heights, one per step.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.
    label : str, optional
        The curve's name in the legend; no legend entry by default.
    xlabel : str, optional
        The horizontal axis label.
    ylabel : str, optional
        The vertical axis label.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.plot(np.arange(len(values)), values, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if label is not None:
        ax.legend(fontsize=8)
    return ax


def plot_rank_frequency(fit: ZipfFit, ax: Axes | None = None) -> Axes:
    """Frequency against rank on log-log axes, with the fitted :math:`C / r^s` line.

    Parameters
    ----------
    fit : ~generativeaikit.ngrams.core.base.ZipfFit
        The curve and its line, from ``zipf_fit``.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.loglog(fit.ranks, fit.frequencies, ".", color=_OBSERVED, ms=3, label="observed")
    line = fit.constant * fit.ranks.astype(float) ** -fit.exponent
    ax.loglog(fit.ranks, line, color=_HIGHLIGHT, label=f"$C / r^{{{fit.exponent:.2f}}}$")
    ax.set_xlabel("rank $r$")
    ax.set_ylabel("frequency")
    ax.legend()
    return ax


def plot_entropies(
    F: FloatArray, ax: Axes | None = None, bounds: EntropyBounds | None = None
) -> Axes:
    """Shannon's :math:`F_N` against :math:`N`, with optional prediction bounds as a band.

    Parameters
    ----------
    F : numpy.ndarray
        ``[F_0, F_1, ..., F_N]`` in bits, as from ``ngram_entropies``.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.
    bounds : ~generativeaikit.ngrams.core.base.EntropyBounds, optional
        Shannon's bounds, from ``shannon_bounds``; no band by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.plot(np.arange(len(F)), F, marker="o", color=_OBSERVED, label="$F_N$")
    if bounds is not None:
        ax.axhspan(bounds.lower, bounds.upper, color=_REFERENCE, alpha=0.4, label="bounds")
    ax.set_xlabel("$N$")
    ax.set_ylabel("bits per letter")
    ax.legend()
    return ax


def plot_good_turing(estimate: GoodTuringEstimate, ax: Axes | None = None) -> Axes:
    """Adjusted counts :math:`r^*` against raw counts :math:`r`, with :math:`r^* = r` dashed.

    Parameters
    ----------
    estimate : ~generativeaikit.ngrams.core.base.GoodTuringEstimate
        The adjusted counts, from ``good_turing``.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.plot(estimate.r, estimate.r, "--", color=_REFERENCE, label="$r^* = r$")
    ax.plot(estimate.r, estimate.r_star, "o-", color=_OBSERVED, ms=3, label="Good-Turing $r^*$")
    ax.set_xlabel("count $r$")
    ax.set_ylabel("adjusted count $r^*$")
    ax.legend()
    return ax


def plot_transitions(
    chain: MarkovChain, labels: Sequence[str] | None = None, ax: Axes | None = None
) -> Axes:
    """The transition matrix as an annotated heat map.

    Parameters
    ----------
    chain : ~generativeaikit.ngrams.core.base.MarkovChain
        The chain, from ``markov_chain``.
    labels : sequence of str, optional
        One name per state.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    P = chain.transition
    ax.imshow(P, cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(*P.shape):
        ax.text(j, i, f"{P[i, j]:.3f}", ha="center", va="center")
    names = list(labels) if labels is not None else [str(i) for i in range(len(P))]
    ax.set_xticks(range(len(P)), names)
    ax.set_yticks(range(len(P)), names)
    ax.set_xlabel("next state")
    ax.set_ylabel("state")
    return ax


def plot_effective_n(result: InfiniGramResult, ax: Axes | None = None) -> Axes:
    """How often each effective n is the longest suffix seen in the corpus.

    Parameters
    ----------
    result : ~generativeaikit.ngrams.core.base.InfiniGramResult
        The matches, from ``infinigram``.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    counts = np.bincount(result.effective_n)
    n = np.flatnonzero(counts)
    ax.bar(n, counts[n], color=_OBSERVED)
    ax.set_yscale("log")
    ax.set_xlabel("effective $n$")
    ax.set_ylabel("positions")
    return ax


def plot_collocations(
    collocations: Collocations,
    tokens: Sequence[str],
    top: int = 15,
    ax: Axes | None = None,
) -> Axes:
    """The ``top`` pairs by association ratio as horizontal bars.

    Parameters
    ----------
    collocations : ~generativeaikit.ngrams.core.base.Collocations
        The scored pairs, from ``association_ratios``.
    tokens : sequence of str
        The word of every id.
    top : int
        How many pairs to draw, highest ratio first.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    pairs = collocations.pairs[:top]
    names = [f"{tokens[x]} … {tokens[y]}" for x, y in pairs]
    ax.barh(names, collocations.pmi[:top], color=_OBSERVED)
    ax.invert_yaxis()
    ax.set_xlabel("association ratio (bits)")
    return ax


def plot_hyperparameters(result: PitmanYorResult, ax: Axes | None = None) -> Axes:
    """Sampled discounts :math:`d_m` per context length across Gibbs sweeps.

    Parameters
    ----------
    result : ~generativeaikit.ngrams.core.base.PitmanYorResult
        The sampler's record, from ``hpylm``.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for m in range(result.discounts.shape[1]):
        ax.plot(result.discounts[:, m], marker="o", label=f"$d_{m}$ (context length {m})")
    ax.set_xlabel("sweep")
    ax.set_ylabel("discount")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    return ax
