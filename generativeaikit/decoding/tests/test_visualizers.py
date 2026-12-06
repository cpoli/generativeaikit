"""The plots draw what they are given."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from generativeaikit import decoding as dec  # noqa: E402
from generativeaikit.decoding.visualizers import plots  # noqa: E402


def teardown_function():
    plt.close("all")


def test_plot_categorical():
    ax = plots.plot_categorical(np.array([0.5, 0.3, 0.2]), np.array([0, 0, 1, 2]))
    assert len(ax.patches) == 3
    assert ax.lines[0].get_ydata().tolist() == [0.5, 0.25, 0.25]


def test_plot_truncation_on_given_axes():
    _, ax = plt.subplots()
    probs = np.array([0.1, 0.6, 0.3])
    out = plots.plot_truncation(probs, {"top-k": np.array([False, True, True])}, ax=ax)
    assert out is ax
    assert [p.get_height() for p in ax.patches] == [0.6, 0.3, 0.1]
    assert ax.get_legend().get_texts()[0].get_text() == "top-k (2)"


def test_plot_curves():
    ax = plots.plot_curves(np.arange(3), {"a": np.ones(3), "b": np.zeros(3)}, "x", "y")
    assert len(ax.lines) == 2
    assert ax.get_xlabel() == "x"


def test_plot_hmm_decoding():
    s = dec.sample_hmm(dec.casino_hmm(), 20, seed=0)
    ax = plots.plot_hmm_decoding(
        s.states, dec.viterbi(dec.casino_hmm(), s.observations).states, s.observations
    )
    assert len(ax.lines) == 2
    assert len(ax.collections) == 1


def test_plot_hypotheses():
    lm = dec.random_markov_lm(3, seed=0)
    res = dec.beam_search(dec.lm_scorer(lm, np.array([0])), 3, 3)
    ax = plots.plot_hypotheses(res)
    assert len(ax.collections) == 2
    assert ax.get_ylabel() == "log probability"


def test_plot_accepted():
    ax = plots.plot_accepted(np.array([0, 2, 2, 4]), 4)
    assert [p.get_height() for p in ax.patches] == [0.25, 0.0, 0.5, 0.0, 0.25]


def test_plot_z_scores():
    ax = plots.plot_z_scores([0.1, -0.5, 1.0], [6.0, 7.5], 4.0)
    assert len(ax.lines) == 1
    assert ax.get_legend() is not None


def test_plot_token_mask():
    idx = dec.token_index(dec.compile_regex("ab+", "ab"), ["a", "b"])
    ax = plots.plot_token_mask(idx, ["a", "b"])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b"]
    assert any(t.get_text().endswith("*") for t in ax.get_yticklabels())
