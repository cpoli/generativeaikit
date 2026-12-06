"""The plots draw what they are given and return the Axes."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from generativeaikit.autoencoders.visualizers import (  # noqa: E402
    plot_codebook_usage,
    plot_curves,
    plot_directions,
    plot_image_grid,
    plot_latents,
    plot_quantization,
    plot_weights,
)


@pytest.fixture(autouse=True)
def _close() -> None:
    yield  # type: ignore[misc]
    plt.close("all")


def test_image_grid_tiles_with_gaps_and_marks_nan() -> None:
    images = np.random.default_rng(0).random((5, 3, 4))
    images[1, 0, 0] = np.nan
    ax = plot_image_grid(images, title="t")
    canvas = ax.images[0].get_array()
    # 5 images, 3 columns -> 2 rows: height 2*4-1, width 3*5-1.
    assert canvas.shape == (7, 14) and ax.get_title() == "t"
    assert canvas.mask[0, 5] and not canvas.mask.sum() - 1
    assert np.allclose(canvas.data[4:7, 0:4], images[3])
    grid = plot_image_grid(np.zeros((2, 3, 2, 2)))
    assert grid.images[0].get_array().shape == (5, 8)
    _, ax2 = plt.subplots()
    assert plot_image_grid(np.zeros((4, 2, 2)), ncols=4, ax=ax2) is ax2


def test_curves_and_reference() -> None:
    ax = plot_curves({"a": ([1, 2], [0.0, 1.0]), "b": ([1, 2], [1.0, 2.0])}, reference=0.5,
                     ylabel="nats", logx=True)  # fmt: skip
    assert len(ax.lines) == 3 and ax.get_xscale() == "log" and ax.get_ylabel() == "nats"
    assert np.allclose(ax.lines[2].get_ydata(), 0.5)
    assert len(plot_curves({"a": ([0], [0])}).lines) == 1
    with pytest.raises(ValueError, match="empty"):
        plot_curves({})


def test_weights_are_symmetric_about_zero() -> None:
    ax = plot_weights(np.array([[1.0, -3.0], [0.5, 2.0]]), title="w")
    assert ax.images[0].get_clim() == (-3.0, 3.0) and ax.get_title() == "w"
    assert plot_weights(np.zeros((2, 2))).images[0].get_clim()[1] > 0


def test_directions_pass_through_the_mean() -> None:
    x = np.random.default_rng(0).normal(size=(50, 2)) + 3.0
    ax = plot_directions(x, np.array([[1.0], [0.0]]), np.array([[0.0, 1.0], [1.0, 0.0]]))
    assert len(ax.lines) == 3
    for line in ax.lines:
        assert np.allclose(np.mean(line.get_xydata(), axis=0), x.mean(axis=0))
    assert len(plot_directions(x, np.eye(2)).lines) == 2


def test_latents_with_and_without_labels() -> None:
    z = np.random.default_rng(0).normal(size=(10, 3))
    ax = plot_latents(z, np.arange(10) % 3, title="z")
    assert np.allclose(ax.collections[0].get_offsets(), z[:, :2]) and ax.get_title() == "z"
    assert len(plot_latents(z).collections) == 1
    with pytest.raises(ValueError, match="two columns"):
        plot_latents(z[:, :1])


def test_codebook_usage_bars_and_uniform_line() -> None:
    ax = plot_codebook_usage(np.array([[4, 0, 0, 0], [1, 1, 1, 1]]))
    heights = [p.get_height() for p in ax.patches]
    assert heights == [4, 0, 0, 0, 1, 1, 1, 1]
    assert np.allclose(ax.lines[0].get_ydata(), 1.0)
    single = plot_codebook_usage(np.array([2, 2]))
    assert [t.get_text() for t in single.get_legend().get_texts()] == ["uniform", "codes"]
    with pytest.raises(ValueError, match="one entry per level"):
        plot_codebook_usage(np.array([1, 2]), labels=["a", "b"])


def test_quantization_staircase_and_gradient() -> None:
    z = np.linspace(-1, 1, 11)[::-1].copy()
    ax = plot_quantization(z, np.round(z), np.ones_like(z))
    assert len(ax.lines) == 3
    assert np.all(np.diff(ax.lines[0].get_xdata()) > 0)  # drawn in sorted order
    assert len(plot_quantization(z, np.round(z)).lines) == 2
