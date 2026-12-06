"""Smoke tests: every plot returns its Axes and covers its branches."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from generativeaikit import diffusion as df  # noqa: E402
from generativeaikit.diffusion.visualizers import plots  # noqa: E402


def teardown_function():
    plt.close("all")


def test_points_field_schedule_trajectories():
    x = np.random.default_rng(0).normal(size=(20, 2))
    assert plots.plot_points(x) is not None
    _, ax = plt.subplots()
    assert plots.plot_points(x, ax, labels=np.arange(20) % 2, reference=x) is ax
    assert plots.plot_score_field(lambda z: -z, ax, n=5) is ax
    s = {"linear": df.linear_schedule(20), "cosine": df.cosine_schedule(20)}
    assert plots.plot_schedule(s, ax) is ax
    assert plots.plot_trajectories(np.stack([x, x * 0.5]), ax, max_paths=5) is ax


def test_images_curve_tokens():
    rng = np.random.default_rng(0)
    _, ax = plt.subplots()
    assert plots.plot_images(rng.uniform(size=(4, 8, 8, 3)), ax, cols=2) is ax
    assert plots.plot_images(rng.normal(size=(3, 3, 8, 8)), ax, titles=["a", "b", "c"]) is ax
    assert plots.plot_images(rng.uniform(size=(2, 1, 8, 8)), ax) is ax
    assert plots.plot_curve(np.ones(5) + np.arange(5), ax) is ax
    _, ax2 = plt.subplots()
    assert plots.plot_curve(np.ones(3), ax2, x=np.arange(3), label="l", logy=True) is ax2
    assert plots.plot_tokens(np.array([[0, 1, 4]]), ax, mask_id=4) is ax
    assert plots.plot_tokens(np.array([[0, 1]]), ax) is ax
