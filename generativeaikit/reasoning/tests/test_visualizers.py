"""The plots draw what they are given."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from generativeaikit.reasoning import visualizers as vis  # noqa: E402
from generativeaikit.reasoning.core import base as B  # noqa: E402


def teardown_function():
    plt.close("all")


def test_icl_and_tables():
    r = B.ICLComparison(np.array([1, 2]), np.array([1.0, 0.5]), np.zeros(2), np.ones(2))
    ax = vis.plot_icl_comparison(r)
    assert [l.get_label() for l in ax.get_lines()] == [
        "transformer",
        "least squares",
        "one GD step",
    ]
    t = B.AccuracyTable(np.array([2, 4]), {"a": np.array([0.2, 0.4]), "b": np.array([0.9, 1.0])})
    ax = vis.plot_accuracy_table(t, xlabel="bits")
    assert ax.get_xlabel() == "bits" and len(ax.get_lines()) == 2
    bars = vis.plot_accuracy_bars(t, column=1).patches
    assert [b.get_height() for b in bars] == [0.4, 1.0]
    assert bars[0].get_facecolor() != bars[1].get_facecolor()


def test_sampling_plots():
    sc = B.SelfConsistency(np.array([1, 3]), np.array([0.7, 0.9]), 0.7, 0.8)
    ax = vis.plot_self_consistency(sc)
    assert ax.get_lines()[0].get_ydata().tolist() == [0.7, 0.9]
    bo = B.BestOfN(np.array([1, 2]), {"random": np.ones(2), "verifier": np.ones(2)})
    ax = vis.plot_best_of_n(bo)
    assert [l.get_linestyle() for l in ax.get_lines()] == ["--", "-"]
    assert ax.get_xscale() == "log"


def test_search_and_other_plots():
    u = B.UCTResult(np.array([1, 2, 3]), np.array([5, 30, 5]), np.zeros(3), 2)
    bars = vis.plot_uct(u).patches
    assert [b.get_height() for b in bars] == [5, 30, 5]
    assert bars[1].get_facecolor() != bars[0].get_facecolor()
    c = B.SearchCurve(np.array([10, 100]), {"uct": np.array([0.5, 1.0])})
    assert vis.plot_search_curve(c).get_xscale() == "log"
    _, given = plt.subplots()
    ax = vis.plot_star(B.STaRHistory(np.array([0.1, 0.3]), np.array([5])), ax=given)
    assert ax is given
    assert ax.get_lines()[0].get_xdata().tolist() == [0, 1]
    ax = vis.plot_budget_curve(B.BudgetCurve(np.array([0, 1]), np.array([0, 1.0]), np.ones(2)))
    assert [t.get_text() for t in ax.texts] == ["budget 0", "budget 1"]
    ax = vis.plot_bias_report(B.BiasReport(1.0, 0.0, 1.0, 0.7, 0.7, 0.0))
    assert len(ax.patches) == 6


def test_monitor_plot():
    h = B.MonitorHistory(np.arange(2), np.array([0.1, 0.9]), np.array([0.7, 0.0]), np.ones(2))
    ax = vis.plot_monitor_history(h)
    assert [l.get_ydata().tolist() for l in ax.get_lines()] == [[0.1, 0.9], [0.7, 0.0]]
