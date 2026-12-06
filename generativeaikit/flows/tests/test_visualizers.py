"""The plots draw what they are given."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from generativeaikit import flows  # noqa: E402
from generativeaikit.flows import visualizers as vis  # noqa: E402


def teardown_function() -> None:
    plt.close("all")


def test_density_and_samples() -> None:
    ax = vis.plot_density(lambda p: -0.5 * (p * p).sum(1), lim=2, n=11)
    mesh = ax.collections[0].get_array()
    assert mesh is not None and mesh.size == 121 and abs(float(mesh.max()) - 1) < 1e-12
    x = np.zeros((5, 2))
    ax = vis.plot_samples_2d(x, real=np.ones((3, 2)))
    assert [len(c.get_offsets()) for c in ax.collections] == [3, 5]
    assert len(vis.plot_samples_2d(x).collections) == 1


def test_curves_and_trajectories() -> None:
    ax = vis.plot_curves({"a": [3, 2, 1], "b": [1, 1, 1]}, log=True)
    assert len(ax.lines) == 2 and ax.get_yscale() == "log" and ax.get_legend() is not None
    ax = vis.plot_curves({"a": [1, 2]})
    assert ax.get_legend() is None and ax.get_yscale() == "linear"
    ax = vis.plot_trajectories(np.zeros((4, 3, 2)))
    assert len(ax.lines) == 3 and len(ax.collections) == 2


def test_vector_field_steps_and_marginal() -> None:
    ax = vis.plot_vector_field(lambda p: -p, n=5)
    assert ax.collections[0].N == 25
    r = flows.StepsReport(straightness=0.5, steps=np.array([1, 2]), error=np.array([0.2, 0.1]))
    ax = vis.plot_steps({"fm": r})
    assert ax.get_xscale() == "log" and "0.500" in ax.get_legend().get_texts()[0].get_text()
    v = np.random.default_rng(0).normal(size=100)
    ax = vis.plot_marginal(v, weights=np.ones(100), reference=([0, 1], [0.4, 0.2]))
    assert len(ax.patches) == 2 and len(ax.lines) == 1
    _, given = plt.subplots()
    assert vis.plot_marginal(v, ax=given) is given and len(given.patches) == 1
