"""Plots for :mod:`generativeaikit.tokens`: each takes ``ax=None`` and returns the
``Axes``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from generativeaikit.tokens.core.base import Embeddings, GlitchReport, Patches

if TYPE_CHECKING:
    ArrayLike = npt.ArrayLike
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    ArrayLike = np.ndarray


__all__: list[str] = [
    "plot_curves",
    "plot_embedding_map",
    "plot_glitch_report",
    "plot_patches",
    "plot_segmentation",
    "plot_similarity",
]

_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def plot_segmentation(pieces: Sequence[str], ax: Axes | None = None) -> Axes:
    """Draw a segmentation as a row of alternately shaded boxes, one per token.

    Parameters
    ----------
    pieces : sequence of str
        The token strings in order.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    x = 0.0
    for k, p in enumerate(pieces):
        w = max(len(p), 1)
        color = _OBSERVED if k % 2 == 0 else _REFERENCE
        ax.add_patch(Rectangle((x, 0), w, 1, color=color, alpha=0.35, ec="white"))
        ax.text(
            x + w / 2, 0.5, p.replace("\n", "\\n"), ha="center", va="center", family="monospace"
        )
        x += w
    ax.set_xlim(0, max(x, 1.0))
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel(f"{len(pieces)} tokens, {int(x)} characters")
    return ax


def plot_curves(
    x: ArrayLike,
    curves: dict[str, ArrayLike],
    xlabel: str = "",
    ylabel: str = "",
    ax: Axes | None = None,
) -> Axes:
    """Plot several named curves over a shared x axis (loss histories, compression rates).

    Parameters
    ----------
    x : array_like
        Shared x values, shape ``(n,)``.
    curves : dict of str to array_like
        Label to y values, each the length of ``x``.
    xlabel, ylabel : str
        Axis labels.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    for label, y in curves.items():
        ax.plot(x, y, marker="o", ms=3, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if curves:
        ax.legend()
    return ax


def plot_patches(
    patches: Patches, data: bytes, threshold: float | None = None, ax: Axes | None = None
) -> Axes:
    """Next-byte entropy along ``data`` with the patch boundaries it induces.

    Parameters
    ----------
    patches : generativeaikit.tokens.core.base.Patches
        The patch boundaries and entropies, from
        :func:`~generativeaikit.tokens.systems.byte_ngram.entropy_patches`.
    data : bytes
        The patched input (its characters label the x axis when short).
    threshold : float, optional
        Drawn as a horizontal line.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    t = np.arange(patches.length)
    ax.plot(t, patches.entropies, color=_OBSERVED, marker=".", label="next-byte entropy")
    for s in patches.starts[1:]:
        ax.axvline(s - 0.5, color=_REFERENCE, lw=1)
    if threshold is not None:
        ax.axhline(threshold, color=_HIGHLIGHT, ls="--", label="threshold")
    if patches.length <= 80:
        ax.set_xticks(t, [chr(b) if 32 < b < 127 else "_" for b in data])
    ax.set_ylabel("entropy (bits)")
    ax.set_title(f"{len(patches.starts)} patches for {patches.length} bytes")
    ax.legend()
    return ax


def plot_embedding_map(
    emb: Embeddings, words: Sequence[str] | None = None, ax: Axes | None = None
) -> Axes:
    """Scatter ``words`` on the top two principal components of their vectors.

    Parameters
    ----------
    emb : generativeaikit.tokens.core.base.Embeddings
        The word vectors.
    words : sequence of str, optional
        The words to show (default: all).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    chosen = list(emb.words if words is None else words)
    V = np.array([emb.vector(w) for w in chosen])
    V = V - V.mean(axis=0)
    _, _, Vt = np.linalg.svd(V, full_matrices=False)
    P = V @ Vt[:2].T
    ax.scatter(P[:, 0], P[:, 1], color=_OBSERVED, s=12)
    for w, (a, b) in zip(chosen, P, strict=True):
        ax.annotate(w, (a, b), fontsize=8, xytext=(2, 2), textcoords="offset points")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    return ax


def plot_similarity(emb: Embeddings, words: Sequence[str], ax: Axes | None = None) -> Axes:
    """Cosine-similarity matrix of ``words`` as a heat map.

    Parameters
    ----------
    emb : generativeaikit.tokens.core.base.Embeddings
        The word vectors.
    words : sequence of str
        The words to compare, in row and column order.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    U = emb.unit()[[emb.index(w) for w in words]]
    im = ax.imshow(U @ U.T, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(words)), list(words), rotation=90)
    ax.set_yticks(range(len(words)), list(words))
    ax.figure.colorbar(im, ax=ax, label="cosine")
    return ax


def plot_glitch_report(report: GlitchReport, ax: Axes | None = None) -> Axes:
    """Training count against embedding norm per token, flagged tokens highlighted.

    Parameters
    ----------
    report : generativeaikit.tokens.core.base.GlitchReport
        The indicators, from :func:`~generativeaikit.tokens.systems.glitch.glitch_report`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    ax = _axes(ax)
    counts = report.train_counts + 1
    ax.scatter(counts, report.embedding_norms, color=_REFERENCE, s=12, label="token")
    f = report.flagged
    ax.scatter(counts[f], report.embedding_norms[f], color=_HIGHLIGHT, s=20, label="flagged")
    ax.set_xscale("log")
    ax.set_xlabel("training count + 1")
    ax.set_ylabel("input embedding norm")
    ax.legend()
    return ax
