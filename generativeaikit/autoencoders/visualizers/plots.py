"""Plots for :mod:`generativeaikit.autoencoders`: each takes ``ax=None`` and returns the
``Axes``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from ... import _validation
from ..core.base import FloatArray, IntArray

__all__ = [
    "plot_codebook_usage",
    "plot_curves",
    "plot_directions",
    "plot_image_grid",
    "plot_latents",
    "plot_quantization",
    "plot_weights",
]

_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def plot_image_grid(
    images: FloatArray,
    ncols: int | None = None,
    vmin: float = 0.0,
    vmax: float = 1.0,
    title: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Tile ``(n, H, W)`` grey images into one picture, one pixel of gap between them.

    ``NaN`` pixels (for example the hidden patches of a masked autoencoder) are drawn
    in pale yellow, apart from the grey scale.

    Parameters
    ----------
    images : numpy.ndarray
        ``(n, H, W)`` images, or ``(rows, cols, H, W)`` to fix the layout.
    ncols : int, optional
        Columns for a 3-d input; by default about :math:`\\sqrt{n}`.
    vmin, vmax : float
        The grey-scale limits.
    title : str, optional
        The title of the axes.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    if images.ndim == 4:
        rows, ncols = images.shape[:2]
        images = images.reshape(-1, *images.shape[2:])
    _validation.array(images, "images", ndim=3, kind="f", finite=False)
    n, h, w = images.shape
    if ncols is None:
        ncols = int(np.ceil(np.sqrt(n)))
    _validation.integer(ncols, "ncols", minimum=1)
    rows = int(np.ceil(n / ncols))
    canvas = np.full((rows * (h + 1) - 1, ncols * (w + 1) - 1), vmin)
    for i, image in enumerate(images):
        r, c = divmod(i, ncols)
        canvas[r * (h + 1) : r * (h + 1) + h, c * (w + 1) : c * (w + 1) + w] = image
    ax = _axes(ax)
    cmap = plt.get_cmap("gray_r").with_extremes(bad="#fde68a")
    ax.imshow(np.ma.masked_invalid(canvas), cmap=cmap, vmin=vmin, vmax=vmax,
              interpolation="nearest")  # fmt: skip
    ax.set_xticks([])
    ax.set_yticks([])
    if title is not None:
        ax.set_title(title)
    return ax


def plot_curves(
    curves: Mapping[str, tuple[Sequence[float] | FloatArray, Sequence[float] | FloatArray]],
    reference: float | None = None,
    reference_label: str = "exact",
    xlabel: str = "step",
    ylabel: str = "",
    logx: bool = False,
    ax: Axes | None = None,
) -> Axes:
    """Several labelled curves ``{label: (x, y)}`` with an optional horizontal reference.

    Parameters
    ----------
    curves : mapping
        Label to ``(x, y)``.
    reference : float, optional
        A dashed line, such as an exact log-likelihood or entropy.
    reference_label : str
        The legend label of the reference line.
    xlabel : str
        The label of the x axis.
    ylabel : str
        The label of the y axis.
    logx : bool
        A logarithmic x axis.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    if not curves:
        raise ValueError("curves must not be empty")
    ax = _axes(ax)
    for label, (x, y) in curves.items():
        ax.plot(x, y, label=label)
    if reference is not None:
        ax.axhline(reference, color=_REFERENCE, linestyle="--", label=reference_label)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    return ax


def plot_weights(weights: FloatArray, title: str | None = None, ax: Axes | None = None) -> Axes:
    """A weight matrix as a red-blue heat map symmetric about zero.

    Parameters
    ----------
    weights : numpy.ndarray
        ``(rows, cols)`` weights.
    title : str, optional
        The title of the axes.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    _validation.array(weights, "weights", ndim=2, kind="f")
    ax = _axes(ax)
    bound = max(float(np.max(np.abs(weights))), 1e-12)
    image = ax.imshow(weights, cmap="RdBu_r", vmin=-bound, vmax=bound, interpolation="nearest")
    ax.figure.colorbar(image, ax=ax, shrink=0.8)
    if title is not None:
        ax.set_title(title)
    return ax


def plot_directions(
    x: FloatArray,
    learned: FloatArray,
    reference: FloatArray | None = None,
    ax: Axes | None = None,
) -> Axes:
    """2-d points with learned directions (columns) and, dashed, reference directions.

    Used to compare a linear autoencoder's decoder columns with the principal axes.

    Parameters
    ----------
    x : numpy.ndarray
        ``(n, 2)`` data.
    learned, reference : numpy.ndarray
        ``(2, k)`` directions drawn from the data mean, scaled to the data spread.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    _validation.array(x, "x", shape=(None, 2), kind="f")
    _validation.array(learned, "learned", shape=(2, None), kind="f")
    ax = _axes(ax)
    mean = x.mean(axis=0)
    spread = 2 * float(np.sqrt(((x - mean) ** 2).sum(axis=1).mean()))
    ax.scatter(x[:, 0], x[:, 1], s=6, color=_REFERENCE, alpha=0.6)
    pairs = [(learned, _OBSERVED, "-", "learned")]
    if reference is not None:
        _validation.array(reference, "reference", shape=(2, None), kind="f")
        pairs.append((reference, _HIGHLIGHT, "--", "reference"))
    for dirs, colour, style, label in pairs:
        for j in range(dirs.shape[1]):
            d = dirs[:, j] / np.linalg.norm(dirs[:, j]) * spread
            ax.plot(
                [mean[0] - d[0], mean[0] + d[0]],
                [mean[1] - d[1], mean[1] + d[1]],
                color=colour,
                linestyle=style,
                label=label if j == 0 else None,
            )
    ax.set_aspect("equal")
    ax.legend()
    return ax


def plot_latents(
    z: FloatArray, labels: IntArray | None = None, title: str | None = None, ax: Axes | None = None
) -> Axes:
    """A scatter of 2-d codes, coloured by an optional integer label.

    Parameters
    ----------
    z : numpy.ndarray
        ``(n, 2)`` codes (the first two columns are used if there are more).
    labels : numpy.ndarray, optional
        ``(n,)`` integer classes.
    title : str, optional
        The title of the axes.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    _validation.array(z, "z", ndim=2, kind="f")
    if z.shape[1] < 2:
        raise ValueError("z needs at least two columns")
    ax = _axes(ax)
    if labels is None:
        ax.scatter(z[:, 0], z[:, 1], s=8, color=_OBSERVED)
    else:
        _validation.array(labels, "labels", shape=(len(z),), kind="iu")
        points = ax.scatter(z[:, 0], z[:, 1], s=8, c=labels, cmap="tab10")
        ax.figure.colorbar(points, ax=ax, shrink=0.8)
    ax.set_xlabel("$z_1$")
    ax.set_ylabel("$z_2$")
    if title is not None:
        ax.set_title(title)
    return ax


def plot_codebook_usage(
    usage: IntArray, labels: Sequence[str] | None = None, ax: Axes | None = None
) -> Axes:
    """How often each code is chosen: one bar group per codebook level.

    Parameters
    ----------
    usage : numpy.ndarray
        ``(K,)`` or ``(levels, K)`` counts, as in :class:`~generativeaikit.autoencoders.VQTraining`.
    labels : sequence of str, optional
        One label per level.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    counts = np.atleast_2d(usage)
    _validation.array(counts, "usage", ndim=2, kind="iu")
    levels, size = counts.shape
    if labels is None:
        labels = [f"level {i}" for i in range(levels)] if levels > 1 else ["codes"]
    if len(labels) != levels:
        raise ValueError("labels needs one entry per level")
    ax = _axes(ax)
    width = 0.8 / levels
    for i, (row, label) in enumerate(zip(counts, labels, strict=True)):
        ax.bar(np.arange(size) + (i - (levels - 1) / 2) * width, row, width, label=label)
    ax.axhline(counts.sum(axis=1).mean() / size, color=_REFERENCE, linestyle="--",
               label="uniform")  # fmt: skip
    ax.set_xlabel("code index")
    ax.set_ylabel("count")
    ax.legend()
    return ax


def plot_quantization(
    z: FloatArray, z_q: FloatArray, grad: FloatArray | None = None, ax: Axes | None = None
) -> Axes:
    """A 1-d quantizer: the staircase ``z -> z_q`` and, optionally, the gradient passed back.

    With the straight-through estimator the gradient is 1 everywhere, though the
    staircase is flat almost everywhere.

    Parameters
    ----------
    z, z_q : numpy.ndarray
        ``(n,)`` inputs and their quantized values.
    grad : numpy.ndarray, optional
        ``(n,)`` the gradient of ``z_q`` with respect to ``z`` used in training.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; a new figure by default.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    _validation.array(z, "z", ndim=1, kind="f")
    _validation.array(z_q, "z_q", shape=z.shape, kind="f")
    ax = _axes(ax)
    order = np.argsort(z)
    ax.plot(z[order], z_q[order], color=_OBSERVED, drawstyle="steps-mid", label="$z_q(z)$")
    ax.plot(z[order], z[order], color=_REFERENCE, linestyle=":", label="identity")
    if grad is not None:
        _validation.array(grad, "grad", shape=z.shape, kind="f")
        ax.plot(z[order], grad[order], color=_HIGHLIGHT, linestyle="--", label="gradient used")
    ax.set_xlabel("$z_e$")
    ax.legend()
    return ax
