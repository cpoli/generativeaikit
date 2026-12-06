import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from generativeaikit.multimodal import AttributeScores  # noqa: E402
from generativeaikit.multimodal.visualizers.plots import (  # noqa: E402
    plot_attribute_scores,
    plot_curves,
    plot_image_grid,
    plot_similarity,
    plot_waveforms,
)


def test_image_grid_places_each_image_and_accepts_masks():
    images = np.zeros((3, 2, 2, 3))
    images[2] = 1.0
    _, ax = plt.subplots()
    assert plot_image_grid(images, cols=2, titles=["a", "b"], ax=ax) is ax
    canvas = ax.get_images()[0].get_array()
    assert canvas.shape == (5, 5, 3)
    assert (canvas[3:5, 0:2] == 1).all() and (canvas[0:2, 0:2] == 0).all()
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b"]
    plt.close("all")
    masks = np.eye(2, dtype=int)[None].repeat(2, axis=0)
    assert plot_image_grid(masks, cols=2).get_images()[0].get_array().shape == (2, 5, 3)
    plt.close("all")


def test_similarity_labels():
    ax = plot_similarity(np.eye(2), rows=["x", "y"], cols=["p", "q"])
    assert [t.get_text() for t in ax.get_yticklabels()] == ["x", "y"]
    assert ax.get_xlabel() == "text"
    plt.close("all")
    assert list(plot_similarity(np.eye(2)).get_yticks()) == []
    plt.close("all")


def test_attribute_bars_have_the_scores_as_heights():
    s = AttributeScores(0.9, 0.8, 0.7, 0.6, 0.5)
    ax = plot_attribute_scores({"m": s})
    assert np.allclose([p.get_height() for p in ax.patches], [0.9, 0.8, 0.7, 0.6, 0.5])
    plt.close("all")


def test_curves_are_running_means():
    ax = plot_curves({"a": [0.0, 2.0, 4.0]}, smooth=2, ylabel="acc")
    line = ax.lines[0]
    assert np.allclose(line.get_xdata(), [1, 2]) and np.allclose(line.get_ydata(), [1, 3])
    assert ax.get_ylabel() == "acc"
    plt.close("all")


def test_waveform_time_axis_in_ms():
    ax = plot_waveforms({"w": np.zeros(4)}, sr=1000)
    assert np.allclose(ax.lines[0].get_xdata(), [0, 1, 2, 3])
    plt.close("all")
