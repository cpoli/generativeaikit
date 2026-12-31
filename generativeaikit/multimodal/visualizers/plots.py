"""Plots for :mod:`generativeaikit.multimodal`: each takes ``ax=None`` and returns the
``Axes``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from generativeaikit.multimodal.core.base import AttributeScores, FloatArray

__all__ = [
    "plot_attribute_scores",
    "plot_curves",
    "plot_image_grid",
    "plot_similarity",
    "plot_waveforms",
]


def _axes(ax: Axes | None) -> Axes:
    return plt.gca() if ax is None else ax


def plot_image_grid(
    images: FloatArray, cols: int = 8, titles: Sequence[str] | None = None, ax: Axes | None = None
) -> Axes:
    """Tile images into one picture, with one-pixel gaps.

    Parameters
    ----------
    images : numpy.ndarray
        ``(n, H, W, 3)`` images in ``[0, 1]``, or ``(n, H, W)`` masks.
    cols : int, default 8
        Images per row.
    titles : sequence of str, optional
        Labels for the columns of the first row.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; the current axes by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Examples
    --------
    >>> import numpy as np
    >>> plot_image_grid(np.zeros((5, 4, 4, 3)), cols=3).get_images()[0].get_array().shape
    (9, 14, 3)
    """
    ax = _axes(ax)
    x = np.asarray(images, dtype=float)
    if x.ndim == 3:
        x = np.repeat(x[..., None], 3, axis=-1)
    n, H, W, _ = x.shape
    rows = -(-n // cols)
    canvas = np.ones((rows * (H + 1) - 1, cols * (W + 1) - 1, 3))
    for i in range(n):
        r, c = divmod(i, cols)
        canvas[r * (H + 1) : r * (H + 1) + H, c * (W + 1) : c * (W + 1) + W] = x[i]
    ax.imshow(np.clip(canvas, 0, 1), interpolation="nearest")
    ax.set_xticks([] if titles is None else [c * (W + 1) + W / 2 - 0.5 for c in range(len(titles))])
    if titles is not None:
        ax.set_xticklabels(titles, rotation=45, ha="right", fontsize=7)
        ax.xaxis.tick_top()
    ax.set_yticks([])
    return ax


def plot_similarity(
    sim: FloatArray,
    rows: Sequence[str] | None = None,
    cols: Sequence[str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Heat map of an image-by-text similarity matrix.

    When row ``i`` and column ``i`` belong together, the matched pairs lie on the diagonal.

    Parameters
    ----------
    sim : numpy.ndarray
        ``(images, texts)`` similarities.
    rows : sequence of str, optional
        Tick labels of the images.
    cols : sequence of str, optional
        Tick labels of the texts.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; the current axes by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Examples
    --------
    >>> import numpy as np
    >>> plot_similarity(np.eye(3)).get_images()[0].get_array().shape
    (3, 3)
    """
    ax = _axes(ax)
    ax.imshow(np.asarray(sim), cmap="viridis")
    for labels, set_ticks, set_text in (
        (rows, ax.set_yticks, ax.set_yticklabels),
        (cols, ax.set_xticks, ax.set_xticklabels),
    ):
        set_ticks(range(len(labels)) if labels is not None else [])
        if labels is not None:
            set_text(labels, fontsize=7)
    ax.set_xlabel("text")
    ax.set_ylabel("image")
    return ax


def plot_attribute_scores(scores: Mapping[str, AttributeScores], ax: Axes | None = None) -> Axes:
    """Grouped bars: per-attribute accuracy (and exact match) of each named model.

    Parameters
    ----------
    scores : Mapping
        Name to :class:`~generativeaikit.multimodal.core.base.AttributeScores`, one bar group each.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; the current axes by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Examples
    --------
    >>> from generativeaikit.multimodal import AttributeScores
    >>> s = AttributeScores(1.0, 0.5, 0.5, 0.25, 0.0)
    >>> len(plot_attribute_scores({"a": s, "b": s}).patches)
    10
    """
    ax = _axes(ax)
    keys = ("shape", "colour", "size", "position", "exact")
    width = 0.8 / max(len(scores), 1)
    for j, (name, s) in enumerate(scores.items()):
        ax.bar(
            np.arange(5) + (j - (len(scores) - 1) / 2) * width,
            [getattr(s, k) for k in keys],
            width,
            label=name,
        )
    ax.set_xticks(range(5))
    ax.set_xticklabels(keys)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("fraction correct")
    ax.legend(fontsize=8)
    return ax


def plot_curves(
    curves: Mapping[str, Sequence[float] | FloatArray],
    smooth: int = 1,
    ylabel: str = "loss",
    ax: Axes | None = None,
) -> Axes:
    """Training curves by name, each a running mean over ``smooth`` steps.

    Parameters
    ----------
    curves : Mapping
        Name to a sequence or array of per-step values.
    smooth : int
        Window of the running mean.
    ylabel : str
        Label of the y axis.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; the current axes by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Examples
    --------
    >>> import numpy as np
    >>> len(plot_curves({"a": np.arange(10.0)}, smooth=4).lines[0].get_xdata())
    7
    """
    ax = _axes(ax)
    for name, y in curves.items():
        v = np.convolve(np.asarray(y, dtype=float), np.ones(smooth) / smooth, mode="valid")
        ax.plot(np.arange(len(v)) + smooth - 1, v, label=name)
    ax.set_xlabel("step")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    return ax


def plot_waveforms(waves: Mapping[str, FloatArray], sr: int = 8000, ax: Axes | None = None) -> Axes:
    """Overlay named waveforms against time in milliseconds.

    Parameters
    ----------
    waves : Mapping
        Name to a 1-D waveform array.
    sr : int
        Sample rate in Hz.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; the current axes by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Examples
    --------
    >>> import numpy as np
    >>> len(plot_waveforms({"a": np.zeros(80), "b": np.ones(80)}).lines)
    2
    """
    ax = _axes(ax)
    for name, w in waves.items():
        w = np.asarray(w, dtype=float)
        ax.plot(1000 * np.arange(len(w)) / sr, w, label=name, lw=1)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("amplitude")
    ax.legend(fontsize=8)
    return ax
