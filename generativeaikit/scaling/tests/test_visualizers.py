"""Every plot draws onto the axes it is given and returns them."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from generativeaikit.scaling import (  # noqa: E402
    ChinchillaBootstrap,
    ChinchillaFit,
    DoubleDescentCurve,
    GrokkingRun,
    IsoFlopFit,
    LearningCurve,
    PowerLawFit,
    Sweep,
)
from generativeaikit.scaling.visualizers import plots  # noqa: E402


def teardown_function() -> None:
    plt.close("all")


def test_plot_power_law_with_and_without_a_fit() -> None:
    fit = PowerLawFit(1.0, 2.0, 0.5, 0.0)
    x = np.geomspace(1, 100, 5)
    _, ax = plt.subplots()
    assert plots.plot_power_law(x, fit.predict(x), ax, predict=fit.predict, label="L(N)") is ax
    assert len(ax.lines) == 2 and ax.get_xscale() == "log"
    assert len(plots.plot_power_law(x, x).lines) == 1


def test_plot_isoflop_marks_the_minima() -> None:
    C = np.repeat([1.0, 2.0], 3)
    N = np.tile([1.0, 2.0, 4.0], 2)
    s = Sweep(N, C / (6 * N), np.ones(6), C, 0 * N)
    fit = IsoFlopFit(np.array([1.0, 2.0]), np.array([2.0, 2.0]), np.ones(2), 0.5, np.zeros(2))
    _, ax = plt.subplots()
    assert plots.plot_isoflop(s, ax, fit=fit) is ax
    assert len(ax.lines) == 3
    assert len(plots.plot_isoflop(s).lines) == 2


def test_plot_learning_curve_and_double_descent() -> None:
    n = np.array([10.0, 100.0])
    c = LearningCurve(n, np.array([0.1, 0.2]), np.array([0.5, 0.3]), np.array([0.5, 0.3]))
    _, ax = plt.subplots()
    assert plots.plot_learning_curve(c, ax) is ax and len(ax.lines) == 3
    plain = plots.plot_learning_curve(LearningCurve(n, n, n), log=False)
    assert len(plain.lines) == 2 and plain.get_xscale() == "linear"
    dd = DoubleDescentCurve(np.array([10, 40]), np.array([0.1, 0.0]), np.array([1.0, 9.0]), 40)
    _, ax = plt.subplots()
    assert plots.plot_double_descent(dd, ax) is ax and len(ax.lines) == 3


def test_plot_grokking_and_series() -> None:
    run = GrokkingRun(np.array([0, 10]), np.ones(2), np.zeros(2), *(np.ones(2) for _ in range(3)))
    _, ax = plt.subplots()
    assert plots.plot_grokking(run, ax, label="wd=1") is ax
    assert ax.lines[0].get_label() == "wd=1 train" and ax.lines[0].get_xdata()[0] == 1
    assert plots.plot_grokking(run).lines[1].get_label() == "validation"
    _, ax = plt.subplots()
    assert plots.plot_series([1, 2], {"a": [1, 2], "b": [2, 1]}, ax) is ax
    assert len(ax.lines) == 2 and ax.get_xscale() == "log"
    assert plots.plot_series([1, 2], {"a": [1, 2]}, logx=False).get_xscale() == "linear"


def test_plot_bootstrap_draws_the_interval_and_the_full_fit() -> None:
    fit = ChinchillaFit(1.69, 406.4, 410.7, 0.34, 0.28, 0.0)
    samples = np.tile(fit.params, (10, 1))
    samples[:, 3] = np.linspace(0.3, 0.4, 10)
    boot = ChinchillaBootstrap(fit, samples)
    _, ax = plt.subplots()
    assert plots.plot_bootstrap(boot, "a", ax, reference=0.5) is ax
    assert abs(ax.lines[0].get_xdata()[0] - fit.a) < 1e-12 and len(ax.lines) == 2
    assert len(plots.plot_bootstrap(boot, "alpha").lines) == 1
