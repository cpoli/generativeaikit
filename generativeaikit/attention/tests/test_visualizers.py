"""Smoke and content tests for the plots."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from generativeaikit.attention import PositionLoss, SinkProfile, softmax_saturation  # noqa: E402
from generativeaikit.attention.visualizers import plots  # noqa: E402


@pytest.fixture(autouse=True)
def _close() -> None:
    yield  # type: ignore[misc]
    plt.close("all")


def test_attention_and_mask() -> None:
    _, given = plt.subplots()
    ax = plots.plot_attention(np.eye(2), given, xlabels=["a", "b"], ylabels=["c", "d"])
    assert ax is given and [t.get_text() for t in ax.get_xticklabels()] == ["a", "b"]
    assert plots.plot_attention(np.eye(2)).get_xlabel() == "key"
    img = plots.plot_mask(np.triu(np.ones((3, 3), bool), 1)).images[0]
    assert np.array_equal(img.get_array(), np.tril(np.ones((3, 3), bool)))


def test_curves_and_bars() -> None:
    ax = plots.plot_curves({"a": np.ones(3)}, logy=True)
    assert ax.get_yscale() == "log" and len(ax.lines) == 1
    ax = plots.plot_curves({"a": np.ones(3)}, x=np.array([2, 4, 6]))
    assert list(ax.lines[0].get_xdata()) == [2, 4, 6]
    assert len(plots.plot_bars({"a": 1.0, "b": 2.0}, reference=0.5).lines) == 1
    assert not plots.plot_bars({"a": 1.0}).lines


def test_position_loss() -> None:
    r = PositionLoss(np.arange(4), np.ones(4), np.zeros(4))
    ax = plots.plot_position_loss({"x": r}, train_length=2, metric="accuracy")
    assert ax.get_ylabel() == "accuracy" and ax.patches
    assert not plots.plot_position_loss({"x": r}).patches
    with pytest.raises(ValueError, match="metric"):
        plots.plot_position_loss({"x": r}, metric="perplexity")


def test_saturation_tradeoff_and_sinks() -> None:
    runs = [softmax_saturation([4, 8], n_samples=8, scaled=s) for s in (True, False)]
    labels = [t.get_text() for t in plots.plot_saturation(runs).get_legend().get_texts()]
    assert labels == ["scaled", "unscaled"]
    ax = plots.plot_tradeoff({"mha": 64.0, "mqa": 16.0}, {"mha": 1.0, "mqa": 1.2})
    assert [t.get_text() for t in ax.texts] == ["mha", "mqa"]
    ax = plots.plot_sink_mass(SinkProfile(np.array([[0.5, 0.2]]), 0.3))
    assert len(ax.patches) == 2 and ax.lines[0].get_ydata()[0] == 0.3
