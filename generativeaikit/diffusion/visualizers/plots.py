"""Plots for :mod:`generativeaikit.diffusion`: each takes ``ax=None`` and returns the ``Axes``."""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from generativeaikit.diffusion.core.base import FloatArray, IntArray, NoiseSchedule

__all__: list[str] = [
    "plot_curve",
    "plot_images",
    "plot_points",
    "plot_schedule",
    "plot_score_field",
    "plot_tokens",
    "plot_trajectories",
]

_OBSERVED = "#2563eb"
_REFERENCE = "#94a3b8"
_HIGHLIGHT = "#dc2626"


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def plot_points(
    x: FloatArray,
    ax: Axes | None = None,
    labels: IntArray | None = None,
    reference: FloatArray | None = None,
    title: str = "",
) -> Axes:
    """A 2D scatter of samples, coloured by ``labels``, over optional ``reference`` points.

    Parameters
    ----------
    x : ndarray
        Samples, shape ``(n, 2)``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Default: a new figure.
    labels : ndarray, optional
        Integer label of each sample, shape ``(n,)``. Default: one colour.
    reference : ndarray, optional
        Points drawn in grey behind the samples, shape ``(m, 2)``.
    title : str, default ""
        Title of the axes.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    if reference is not None:
        ax.scatter(reference[:, 0], reference[:, 1], s=4, c=_REFERENCE, alpha=0.4, label="data")
    if labels is None:
        ax.scatter(x[:, 0], x[:, 1], s=4, c=_OBSERVED, alpha=0.6, label="samples")
    else:
        ax.scatter(x[:, 0], x[:, 1], s=4, c=labels, cmap="tab10", alpha=0.6)
    ax.set_aspect("equal")
    ax.set_title(title)
    return ax


def plot_score_field(
    score_fn: Callable[[FloatArray], FloatArray],
    ax: Axes | None = None,
    lim: float = 3.0,
    n: int = 15,
    color: str = _OBSERVED,
) -> Axes:
    """Arrows of a 2D score ``grad log p`` on an ``n x n`` grid over ``[-lim, lim]^2``.

    Parameters
    ----------
    score_fn : callable
        Score ``s(x)``: points ``(m, 2)`` in, ``(m, 2)`` out.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Default: a new figure.
    lim : float, default 3.0
        Half-width of the plotted square.
    n : int, default 15
        Number of arrows along each side.
    color : str, optional
        Colour of the arrows. Default: blue.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    g = np.linspace(-lim, lim, n)
    X, Y = np.meshgrid(g, g)
    pts = np.stack([X.ravel(), Y.ravel()], 1)
    s = score_fn(pts)
    ax.quiver(pts[:, 0], pts[:, 1], s[:, 0], s[:, 1], color=color, angles="xy")
    ax.set_aspect("equal")
    return ax


def plot_schedule(schedules: dict[str, NoiseSchedule], ax: Axes | None = None) -> Axes:
    """``abar_t`` against ``t / T``, one line per schedule.

    Parameters
    ----------
    schedules : dict
        A :class:`~generativeaikit.diffusion.NoiseSchedule` for each legend label.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Default: a new figure.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    for name, s in schedules.items():
        ax.plot(np.arange(s.T + 1) / s.T, s.alpha_bars, label=name)
    ax.set_xlabel("t / T")
    ax.set_ylabel(r"$\bar\alpha_t$")
    ax.legend()
    return ax


def plot_images(
    images: FloatArray, ax: Axes | None = None, cols: int = 8, titles: list[str] | None = None
) -> Axes:
    """Tile ``(n, H, W, C)`` or ``(n, C, H, W)`` images in ``[-1, 1]`` or ``[0, 1]`` in a grid.

    Parameters
    ----------
    images : ndarray
        Images, shape ``(n, H, W, C)`` or ``(n, C, H, W)``, with 1 or 3 channels. Any negative value
        means the range is ``[-1, 1]``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Default: a new figure.
    cols : int, default 8
        Number of images per row.
    titles : list of str, optional
        Captions, joined into one title above the grid.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    x = np.asarray(images, dtype=np.float64)
    if x.shape[1] in (1, 3) and x.shape[-1] not in (1, 3):
        x = x.transpose(0, 2, 3, 1)
    if np.min(x) < 0:
        x = (x + 1) / 2
    x = np.clip(x, 0, 1)
    n, H, W, C = x.shape
    rows = -(-n // cols)
    grid = np.ones((rows * (H + 1) + 1, cols * (W + 1) + 1, C))
    for k in range(n):
        r, c = divmod(k, cols)
        grid[1 + r * (H + 1) : 1 + r * (H + 1) + H, 1 + c * (W + 1) : 1 + c * (W + 1) + W] = x[k]
    ax.imshow(grid[..., 0] if C == 1 else grid, cmap="gray" if C == 1 else None)
    ax.set_axis_off()
    if titles is not None:
        ax.set_title("  ".join(titles))
    return ax


def plot_trajectories(path: FloatArray, ax: Axes | None = None, max_paths: int = 50) -> Axes:
    """2D sampler trajectories ``(steps, n, 2)``: lines from start (grey) to end (red).

    Parameters
    ----------
    path : ndarray
        Saved states of a sampler, shape ``(steps, n, 2)``, as in ``Samples.path``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Default: a new figure.
    max_paths : int, default 50
        Largest number of trajectories to draw.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    p = path[:, :max_paths]
    for j in range(p.shape[1]):
        ax.plot(p[:, j, 0], p[:, j, 1], color=_REFERENCE, lw=0.6)
    ax.scatter(p[0, :, 0], p[0, :, 1], s=6, c=_REFERENCE)
    ax.scatter(p[-1, :, 0], p[-1, :, 1], s=6, c=_HIGHLIGHT)
    ax.set_aspect("equal")
    return ax


def plot_curve(
    y: FloatArray,
    ax: Axes | None = None,
    x: FloatArray | None = None,
    label: str | None = None,
    logy: bool = False,
) -> Axes:
    """A line, e.g. a loss curve or an error against steps; a legend appears with ``label``.

    Parameters
    ----------
    y : ndarray
        Values, shape ``(n,)``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Default: a new figure.
    x : ndarray, optional
        Horizontal positions, shape ``(n,)``. Default: ``0 .. n - 1``.
    label : str, optional
        Legend label. Default: no legend.
    logy : bool, default False
        Whether the vertical axis is logarithmic.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    ax.plot(np.arange(len(y)) if x is None else x, y, label=label)
    if logy:
        ax.set_yscale("log")
    if label is not None:
        ax.legend()
    return ax


def plot_tokens(tokens: IntArray, ax: Axes | None = None, mask_id: int | None = None) -> Axes:
    """Token sequences ``(n, L)`` as a heatmap; ``mask_id`` cells are drawn in white.

    Parameters
    ----------
    tokens : ndarray
        Token sequences, integers, shape ``(n, L)``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Default: a new figure.
    mask_id : int, optional
        Id drawn in white. Default: none.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    ax = _axes(ax)
    data = np.ma.masked_equal(tokens, -1 if mask_id is None else mask_id)
    ax.imshow(data, cmap="viridis", aspect="auto", interpolation="nearest")
    ax.set_xlabel("position")
    ax.set_ylabel("sequence")
    return ax
