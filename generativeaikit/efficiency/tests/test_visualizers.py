"""The plots draw what they are given."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from generativeaikit.efficiency import visualizers as vis  # noqa: E402


def teardown_function() -> None:
    plt.close("all")


def test_sweep_draws_each_method_and_baseline() -> None:
    _, given = plt.subplots()
    ax = vis.plot_sweep([2, 3, 4], {"rtn": [9, 8, 7], "gptq": [8, 7, 6]}, ax=given)
    assert ax is given and [ln.get_label() for ln in ax.get_lines()] == ["rtn", "gptq"]
    ax = vis.plot_sweep([0.1, 0.5], {"obs": [1, 2]}, baseline=0.5, xlabel="sparsity", log=True)
    assert ax.get_lines()[1].get_ydata()[0] == 0.5 and ax.get_yscale() == "log"
    assert ax.get_xlabel() == "sparsity"


def test_curves_smoothing_and_log() -> None:
    y = np.arange(1.0, 11.0)
    ax = vis.plot_curves({"d": y})
    assert ax.get_legend() is None and ax.get_lines()[0].get_ydata().tolist() == y.tolist()
    ax = vis.plot_curves({"d": y, "g": y[:2]}, smooth=3, log=True)
    smooth, short = ax.get_lines()
    assert np.allclose(smooth.get_ydata(), np.arange(2.0, 10.0))
    assert smooth.get_xdata().tolist() == list(range(2, 10))
    assert short.get_ydata().tolist() == [1.0, 2.0] and ax.get_yscale() == "log"


def test_bars_highlight_and_baseline() -> None:
    ax = vis.plot_bars({"a": 1.0, "b": 2.0}, baseline=1.5, highlight="b", ylabel="ppl")
    assert [p.get_height() for p in ax.patches] == [1.0, 2.0]
    assert ax.patches[0].get_facecolor() != ax.patches[1].get_facecolor()
    assert len(ax.get_lines()) == 1 and ax.get_ylabel() == "ppl"
    assert len(vis.plot_bars({"a": 1.0}).get_lines()) == 0


def test_matrix_and_histogram() -> None:
    m = np.eye(3) > 0
    ax = vis.plot_matrix(m, title="mask")
    assert np.array_equal(ax.images[0].get_array(), np.eye(3)) and ax.get_title() == "mask"
    assert len(ax.figure.axes) == 2
    assert len(vis.plot_matrix(m, colorbar=False).figure.axes) == 1
    ax = vis.plot_histogram(np.zeros((4, 4)), levels=[-1.0, 0.0, 1.0], bins=5)
    assert sum(p.get_height() for p in ax.patches) == 16 and len(ax.get_lines()) == 3
    assert len(vis.plot_histogram([1.0, 2.0]).get_lines()) == 0
