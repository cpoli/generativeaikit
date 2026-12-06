"""Every plot returns the Axes it drew on."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.tools import (
    DebateResult,
    DiffusionResult,
    InterpolationCurve,
    PositionCurve,
    ReflexionResult,
    ToolCallFilter,
)
from generativeaikit.tools.visualizers import plots


def teardown_function():
    plt.close("all")


def test_retrieval_plots():
    _, ax = plt.subplots()
    assert plots.plot_recall_at_k([1, 5, 10], {"bm25": [0.2, 0.5, 0.7]}, ax=ax) is ax
    assert len(ax.lines) == 1 and ax.get_xscale() == "log"
    ax = plots.plot_recall_cost({"lsh": ([10, 100], [0.4, 0.9])}, total=1000)
    assert len(ax.lines) == 2
    assert len(plots.plot_recall_cost({"pq": ([5], [0.5])}).lines) == 1


def test_interpolation_and_position_plots():
    curve = InterpolationCurve(np.array([0.0, 0.5, 1.0]), np.array([10.0, 8.0, 12.0]))
    ax = plots.plot_interpolation(curve, label="knn")
    star = ax.lines[-1]
    assert star.get_xdata()[0] == 0.5 and star.get_ydata()[0] == 8.0
    pc = PositionCurve(np.arange(3), np.array([0.9, 0.5, 0.8]))
    assert len(plots.plot_position_curves({"a": pc, "b": pc}).lines) == 2


def test_agent_plots():
    r = ReflexionResult(np.array([[False, True], [False, False]]), ((), ()))
    ax = plots.plot_solved_by({"m": r})
    assert np.allclose(ax.lines[0].get_ydata(), [0, 0.5])
    d = DebateResult(np.array([[[0, 1]], [[0, 0]]]), np.array([0, 0]))
    assert len(plots.plot_debate({"x": d}).lines) == 2
    v = DiffusionResult(np.array([0.1, 0.5, 1.0]), 1.0)
    assert "attended 1.00" in plots.plot_diffusion({"full": v}).get_legend_handles_labels()[1][0]
    ax = plots.plot_rates({"react": 0.5, "cot": 0.25})
    assert [p.get_height() for p in ax.patches] == [0.5, 0.25]


def test_call_gain_and_heatmap():
    f = ToolCallFilter(
        np.array([0, 0, 1, 1]),
        np.array([3, 4, 5, 6]),
        np.array([1.0, 3.0, 2.0, 5.0]),
        np.array([False, True, True, True]),
    )
    ax = plots.plot_call_gain(f, tau=1.0)
    assert [p.get_height() for p in ax.patches] == [1.5, 4.0] and len(ax.lines) == 1
    assert len(plots.plot_call_gain(f).lines) == 0
    ax = plots.plot_heatmap(np.eye(2), ["a", "b"], ["c", "d"])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b"]
    assert len(plots.plot_heatmap(np.eye(2)).images) == 1
