"""The plots draw what they are given."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from generativeaikit import ngrams as ng  # noqa: E402
from generativeaikit.ngrams import visualizers as vis  # noqa: E402

IDS = np.array([0, 1, 2, 1, 0, 2, 2, 1, 0, 1, 1, 2, 0, 0, 1, 3, 1, 2, 0, 1, 2, 2, 3, 0, 1, 1])


def teardown_function():
    plt.close("all")


def test_smoothing_perplexity_and_curve():
    cmp = ng.compare_smoothing(IDS, IDS[:12], 4, 2, methods=["add-one", "Kneser-Ney"])
    ax = vis.plot_smoothing_comparison(cmp)
    assert [line.get_label() for line in ax.get_lines()] == ["add-one", "Kneser-Ney"]
    assert ax.get_xscale() == "log"
    ax = vis.plot_perplexities(["a", "b"], [3.0, 2.0], highlight="b")
    bars = ax.patches
    assert [b.get_width() for b in bars] == [3.0, 2.0]
    assert bars[0].get_facecolor() != bars[1].get_facecolor()
    ax = vis.plot_curve(np.array([3.0, 2.0, 1.0]))
    assert ax.get_legend() is None and ax.get_lines()[0].get_ydata().tolist() == [3, 2, 1]
    assert vis.plot_curve(np.ones(2), ax, label="x").get_legend() is not None


def test_statistics_plots():
    fit = ng.zipf_fit(ng.rank_frequency(IDS))
    ax = vis.plot_rank_frequency(fit)
    assert len(ax.get_lines()) == 2 and ax.get_xscale() == "log"
    F = ng.ngram_entropies(IDS, 4, 2)
    assert len(vis.plot_entropies(F).patches) == 0
    bounds = ng.EntropyBounds(np.array([1.0]), 1.5, 0.5)
    assert len(vis.plot_entropies(F, bounds=bounds).patches) == 1
    ax = vis.plot_good_turing(ng.good_turing(np.array([1, 1, 1, 2, 2, 3])))
    assert ax.get_lines()[1].get_xdata().tolist() == [1, 2, 3]
    chain = ng.markov_chain(np.array([0, 1, 1, 0, 1]), 2)
    assert len(vis.plot_transitions(chain).texts) == 4
    labels = [t.get_text() for t in vis.plot_transitions(chain, ["v", "c"]).get_xticklabels()]
    assert labels == ["v", "c"]
    col = ng.association_ratios(IDS, 4, window=3, min_count=1)
    ax = vis.plot_collocations(col, ["a", "b", "c", "d"], top=3)
    assert len(ax.patches) == 3


def test_infinigram_and_pitman_yor_plots():
    sa = ng.build_suffix_array(IDS)
    res = ng.infinigram(sa, IDS[:10])
    ax = vis.plot_effective_n(res)
    assert sum(b.get_height() for b in ax.patches) == len(res.effective_n)
    fit = ng.hpylm(IDS, 4, 2, sweeps=2)
    assert len(vis.plot_hyperparameters(fit).get_lines()) == 2
