"""Tests for :mod:`generativeaikit.recurrent.visualizers.plots`."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import recurrent as rc
from generativeaikit.recurrent.visualizers import plots


def teardown_function() -> None:
    plt.close("all")


def test_plot_curves() -> None:
    ax = plots.plot_curves({"a": np.array([3.0, 2.0, 1.0])}, logy=True)
    assert ax.get_yscale() == "log" and len(ax.lines) == 1
    _, ax2 = plt.subplots()
    assert plots.plot_curves({"b": np.ones(2)}, x=np.array([1.0, 5.0]), ax=ax2) is ax2
    assert ax2.lines[0].get_xdata().tolist() == [1.0, 5.0]


def test_plot_recall_curve() -> None:
    c = rc.RecallCurve(("softmax", "delta"), np.array([1, 2]), np.array([[1.0, 1.0], [1.0, 0.5]]))
    ax = plots.plot_recall_curve(c, xlabel="pairs")
    assert len(ax.lines) == 2 and ax.lines[0].get_linestyle() == "--"
    assert ax.get_xlabel() == "pairs"


def test_plot_gradient_flow() -> None:
    g = rc.jacobian_norms(0.5 * np.eye(2), np.zeros((5, 2)))
    ax = plots.plot_gradient_flow({"rnn": g})
    assert ax.get_yscale() == "log"
    assert np.allclose(ax.lines[0].get_ydata(), g.norms)


def test_plot_capacity() -> None:
    c = rc.CapacityCurve(np.array([0.05, 0.2]), np.array([1.0, 0.4]))
    ax = plots.plot_capacity(c)
    assert len(ax.lines) == 2


def test_plot_heatmap() -> None:
    ax = plots.plot_heatmap(rc.decay_mask(4, 0.5), title="decay")
    assert ax.get_title() == "decay" and len(ax.images) == 1


def test_plot_sequence() -> None:
    ax = plots.plot_sequence(np.arange(4.0))
    assert len(ax.lines) == 1 and ax.get_legend() is None
    ax = plots.plot_sequence(np.ones((4, 2)), labels=("a", "b"), reference=np.zeros(4))
    assert len(ax.lines) == 3 and ax.get_legend() is not None
