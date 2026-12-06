"""Tests for :mod:`generativeaikit.tokens.visualizers.plots`."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from generativeaikit.tokens.core.base import Embeddings, GlitchReport, Patches  # noqa: E402
from generativeaikit.tokens.visualizers import plots  # noqa: E402


@pytest.fixture(autouse=True)
def _close() -> object:
    yield
    plt.close("all")


EMB = Embeddings(("a", "b", "c"), np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]]))


def test_segmentation_spans_the_text() -> None:
    ax = plots.plot_segmentation(["to", " be", "\n", ""])
    assert len(ax.patches) == 4 and ax.get_xlim() == (0.0, 7.0)
    assert ax.texts[2].get_text() == "\\n"
    assert plots.plot_segmentation([]).get_xlim() == (0.0, 1.0)


def test_curves() -> None:
    ax = plots.plot_curves([1, 2], {"bpe": [3, 2], "unigram": [3, 1]}, "vocab", "tokens")
    assert len(ax.lines) == 2 and ax.get_legend() is not None
    assert plots.plot_curves([1], {}).get_legend() is None


def test_patches() -> None:
    p = Patches(np.array([0, 2]), np.array([3.0, 1.0, 4.0]), 3)
    ax = plots.plot_patches(p, b"a\nb", threshold=2.0)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "_", "b"]
    assert len(ax.lines) == 3  # curve, one boundary, threshold
    long = Patches(np.array([0]), np.zeros(100), 100)
    assert len(plots.plot_patches(long, b"x" * 100).lines) == 1


def test_embedding_map_and_similarity() -> None:
    _, ax = plt.subplots()
    assert plots.plot_embedding_map(EMB, ax=ax) is ax
    assert len(ax.texts) == 3
    assert len(plots.plot_embedding_map(EMB, ["a", "c"]).texts) == 2
    ax = plots.plot_similarity(EMB, ["a", "b"])
    assert np.allclose(ax.images[0].get_array(), np.eye(2))


def test_glitch_report() -> None:
    r = GlitchReport(np.array([0, 5, 9]), np.array([0.1, 1.0, 2.0]), np.zeros(3), np.array([0]))
    ax = plots.plot_glitch_report(r)
    assert ax.collections[1].get_offsets().tolist() == [[1.0, 0.1]]
