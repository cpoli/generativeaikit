"""The plots draw what they are given."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from generativeaikit import adversarial as adv  # noqa: E402
from generativeaikit.adversarial import visualizers as vis  # noqa: E402


def teardown_function():
    plt.close("all")


def test_samples_and_mode_counts():
    means = adv.mixture_means(4, 1.0)
    _, given = plt.subplots()
    ax = vis.plot_samples_2d(np.zeros((5, 2)), ax=given)
    assert ax is given and len(ax.collections) == 1
    ax = vis.plot_samples_2d(np.zeros((5, 2)), means=means, real=np.ones((3, 2)))
    assert [c.get_label() for c in ax.collections] == ["real", "generated", "modes"]
    cov = adv.mode_coverage(np.repeat(means[:3], [10, 6, 0][:3], axis=0), means, scale=0.1)
    ax = vis.plot_mode_counts(cov)
    heights = [p.get_height() for p in ax.patches]
    assert heights == [10, 6, 0, 0]
    assert ax.patches[0].get_facecolor() != ax.patches[3].get_facecolor()
    assert "2/4 modes" in ax.get_title()


def test_curves_smoothing_and_log():
    y = np.arange(1.0, 11.0)
    ax = vis.plot_curves({"d": y})
    assert ax.get_legend() is None and ax.get_lines()[0].get_ydata().tolist() == y.tolist()
    ax = vis.plot_curves({"d": y, "g": y[:2]}, smooth=3, log=True)
    smooth = ax.get_lines()[0]
    assert np.allclose(smooth.get_ydata(), np.arange(2.0, 10.0))
    assert smooth.get_xdata().tolist() == list(range(2, 10))
    assert ax.get_lines()[1].get_ydata().tolist() == [1.0, 2.0]  # too short to smooth
    assert ax.get_yscale() == "log" and ax.get_legend() is not None


def test_image_grid_grey_and_rgb():
    grey = np.zeros((3, 1, 4, 4))
    grey[1] = 1.0
    ax = vis.plot_image_grid(grey, columns=2)
    img = ax.get_images()[0].get_array()
    assert img.shape == (2 * 5 + 1, 2 * 5 + 1)
    assert img[1, 7] == 1.0 and img[1, 1] == 0.0
    ax = vis.plot_image_grid(np.full((2, 3, 4, 4), 2.0))
    assert ax.get_images()[0].get_array().shape == (6, 11, 3)
    assert ax.get_images()[0].get_array().max() == 1.0


def test_trajectories_parallel_lines_tradeoff_codebook():
    t = adv.dirac_gan(1.0, 0.5, steps=20, lr=0.1)
    ax = vis.plot_trajectories({"sim": t})
    assert ax.get_lines()[0].get_xydata().shape == (21, 2)
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["sim"]
    lines = adv.parallel_lines(np.linspace(-1, 1, 5))
    ax = vis.plot_parallel_lines(lines)
    kl = ax.get_lines()[3].get_ydata()
    assert np.isnan(kl[0]) and kl[2] == 0
    ax = vis.plot_tradeoff([1.0, 2.0], [3.0, 1.0], ["a=0.5", "a=2"], xlabel="x")
    assert [a.get_text() for a in ax.texts] == ["a=0.5", "a=2"] and ax.get_xlabel() == "x"
    ax = vis.plot_codebook_usage([3, 0, 1])
    assert [p.get_height() for p in ax.patches] == [3, 0.2, 1]
    assert ax.get_title() == "2/3 codes used"
