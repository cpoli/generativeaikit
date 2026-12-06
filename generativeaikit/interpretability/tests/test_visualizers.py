"""Smoke and content tests for the plots."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from generativeaikit.interpretability import (  # noqa: E402
    AttributionGraph,
    GrokRun,
    PatchingResult,
    ShapleyValues,
)
from generativeaikit.interpretability.visualizers import plots  # noqa: E402


@pytest.fixture(autouse=True)
def _close() -> None:
    yield  # type: ignore[misc]
    plt.close("all")


def test_heatmaps() -> None:
    ax = plots.plot_heatmap(np.zeros((2, 3)), xlabels=list("abc"), ylabels=list("xy"))
    assert [t.get_text() for t in ax.get_xticklabels()] == list("abc")
    clim = plots.plot_heatmap(np.array([[1.0, 2.0]]), symmetric=False).images[0].get_clim()
    assert clim == (1.0, 2.0)
    _, given = plt.subplots()
    ax = plots.plot_attention(np.eye(2), ["a", "b"], ax=given)
    assert ax is given
    assert ax.get_xlabel() == "key"
    r = PatchingResult(("a", "b"), np.array([[1.0, 0.0], [0.5, 0.0]]), 1.0, 0.0)
    assert plots.plot_patching(r).get_xlabel() == "position"


def test_image_attribution() -> None:
    assert plots.plot_image_attribution(np.zeros((4, 4, 3)), np.ones((4, 4))).images
    assert len(plots.plot_image_attribution(np.zeros((4, 4)), np.zeros((4, 4))).images) == 2


def test_bars_and_shapley() -> None:
    ax = plots.plot_bars(np.array([1.0, -1.0]), errors=np.array([0.1, 0.1]))
    assert len(ax.patches) == 2 and ax.get_legend() is None
    s = ShapleyValues(np.array([0.5, 0.25]), 0.1)
    ax = plots.plot_shapley(s, s)
    assert ax.get_legend() is not None and "0.100" in ax.get_title()
    assert plots.plot_shapley(s).get_legend() is None
    assert plots.plot_fourier_norms(np.ones(3)).get_xlabel() == "frequency k"


def test_curves_and_grokking() -> None:
    assert plots.plot_curves(np.arange(3), {"a": np.ones(3)}, logy=True).get_yscale() == "log"
    z = np.ones(2)
    run = GrokRun(None, np.array([0, 1]), z, z, z, z, z, z, np.ones((2, 3)), np.array([1]))
    assert len(plots.plot_grokking(run).lines) == 2
    assert len(plots.plot_grokking(run, measures=True).lines) == 4


def test_feature_geometry() -> None:
    ax = plots.plot_feature_geometry(np.array([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]]))
    assert len(ax.texts) == 6  # three arrows and three labels
    with pytest.raises(ValueError, match="2, n"):
        plots.plot_feature_geometry(np.ones((3, 2)))


def test_attribution_graph_plot() -> None:
    labels = ("emb@0", "emb@1", "L0F2@1", "err L0@1", "logit")
    kinds = ("input", "input", "feature", "error", "output")
    A = np.zeros((5, 5))
    A[2, 0], A[4, 2], A[4, 3], A[4, 1] = 1.0, -2.0, 0.5, 0.0
    g = AttributionGraph(labels, kinds, np.zeros(5), A, np.zeros(5), np.zeros(5))
    ax = plots.plot_attribution_graph(g)
    assert len(ax.texts) == 4  # emb@1 has no nonzero edge
    empty = AttributionGraph(labels, kinds, np.zeros(5), np.zeros((5, 5)), np.zeros(5), np.zeros(5))
    assert not plots.plot_attribution_graph(empty).texts
