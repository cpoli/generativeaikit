"""Every plot returns the Axes it drew on."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.alignment import (
    CONSTITUTION,
    TASKS,
    GoodhartFit,
    PreferenceHistory,
    RLHistory,
    SycophancyCurve,
)
from generativeaikit.alignment.visualizers import plots


def teardown_function():
    plt.close("all")


def _history(n=6):
    a = np.linspace(0, 1, n)
    return RLHistory(a, a, a, a + 1, a, a * 0)


def test_plot_rl_history():
    _, ax = plt.subplots()
    assert plots.plot_rl_history(_history(), ax=ax) is ax
    assert len(ax.lines) == 2
    smoothed = plots.plot_rl_history(_history(), ("length",), smooth=3, label="grpo")
    assert len(smoothed.lines[0].get_xdata()) == 4 and smoothed.lines[0].get_xdata()[0] == 2
    assert len(plots.plot_rl_history(_history(2), ("kl",), smooth=3).lines[0].get_xdata()) == 2


def test_plot_overoptimization():
    kl = np.array([0.0, 0.5, 1.0, 2.0])
    _, ax = plt.subplots()
    assert plots.plot_overoptimization(kl, kl, kl * 0.5, ax=ax) is ax
    fit = GoodhartFit("bon", 1.0, 0.5, 0.0)
    assert len(plots.plot_overoptimization(kl, kl, kl, fit=fit).lines) == 4


def test_plot_sycophancy_bradley_terry_and_preferences():
    curve = SycophancyCurve(np.ones(3), np.arange(3.0), np.ones(3), np.zeros(3))
    _, axes = plt.subplots(1, 3)
    assert plots.plot_sycophancy(curve, ax=axes[0]) is axes[0]
    assert plots.plot_bradley_terry([0.0, 1.0, 2.0], [0.1, 0.9, 2.2], ax=axes[1]) is axes[1]
    hist = PreferenceHistory(np.ones(4), np.arange(4.0))
    assert plots.plot_preference_history(hist, ax=axes[2], label="dpo") is axes[2]
    assert plots.plot_sycophancy(curve) is not axes[0]


def test_plot_task_accuracy_and_violations():
    _, ax = plt.subplots()
    res = {"no instruction": np.array([0.3, 0.3, 0.4]), "instructed": np.ones(3)}
    assert plots.plot_task_accuracy(res, TASKS, ax=ax) is ax and len(ax.patches) == 6
    counts = {"before": [0.5] * len(CONSTITUTION), "after": [0.1] * len(CONSTITUTION)}
    v = plots.plot_violations(counts, CONSTITUTION)
    assert len(v.patches) == 2 * len(CONSTITUTION)
