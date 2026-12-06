"""The plots draw what they are given."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import generativeaikit.evaluation as ev  # noqa: E402
from generativeaikit.evaluation import visualizers as vis  # noqa: E402


def teardown_function():
    plt.close("all")


def test_edit_alignment_and_bars():
    ref, hyp = ["the", "cat", "sat", "down"], ["a", "cat", "sat", "on", "down"]
    al = ev.levenshtein(ref, hyp)
    ax = vis.plot_edit_alignment(al, ref, hyp)
    texts = [t.get_text() for t in ax.texts]
    assert (
        len(ax.patches) == len(al.operations) and texts.count("—") == al.insertions + al.deletions
    )
    ax = vis.plot_metric_bars(["a", "b"], np.array([0.3, 0.5]), np.array([0.1, 0.1]), highlight="b")
    bars = [p for p in ax.patches]
    assert [b.get_width() for b in bars] == [0.3, 0.5]
    assert bars[0].get_facecolor() != bars[1].get_facecolor()


def test_curves_with_and_without_reference():
    x = np.arange(3.0)
    _, given = plt.subplots()
    assert vis.plot_curves(x, {"a": x}, ax=given) is given
    ax = vis.plot_curves(x, {"a": x, "b": 2 * x}, reference=1.0)
    assert len(ax.get_lines()) == 3 and ax.get_legend() is not None
    ax = vis.plot_curves(x, {"a": x})
    assert len(ax.get_lines()) == 1 and ax.get_legend() is None


def test_reliability_skips_empty_bins():
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.45, 0.55]])
    d = ev.reliability_diagram(probs, np.array([0, 1, 1]), bins=10)
    ax = vis.plot_reliability(d)
    assert len(ax.patches) == 2 * int((d.counts > 0).sum())
    assert ax.get_title().startswith("ECE")


def test_rating_plots():
    votes = ev.simulate_votes(np.array([-1.0, 0.0, 1.0]), 200, seed=0)
    elo = ev.elo_ratings(votes, 3)
    ax = vis.plot_rating_trajectories(elo)
    assert len(ax.get_lines()) == 3 and len(ax.get_lines()[0].get_xdata()) == 201
    ax = vis.plot_rating_trajectories(elo, names=["x", "y", "z"])
    assert ax.get_lines()[2].get_label() == "z"
    bt = ev.bradley_terry(votes, 3).scores
    ax = vis.plot_rating_recovery(votes.skills, {"BT": bt}, bt - 0.1, bt + 0.1)
    assert len(ax.collections) == 2
    ax = vis.plot_rating_recovery(votes.skills, {"BT": bt})
    assert len(ax.collections) == 1


def test_feature_scatter_uses_principal_axes():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 4)) * np.array([5.0, 1.0, 0.1, 0.1])
    ax, w = vis.plot_feature_scatter({"a": x[:100], "b": x[100:]})
    assert abs(abs(w[0, 0]) - 1) < 0.05 and len(ax.collections) == 2


def test_divergence_plots():
    p, q = np.array([0.5, 0.3, 0.2]), np.array([0.2, 0.3, 0.5])
    ax = vis.plot_prd_curves({"m": ev.prd_curve(p, q, 21)})
    assert len(ax.get_lines()) == 1
    r = ev.mauve(p, q)
    ax = vis.plot_mauve_curve({"m": r})
    assert f"{r.score:.3f}" in ax.get_lines()[0].get_label()


def test_similarity_and_histograms():
    sim = np.array([[0.9, 0.1], [0.2, 0.7]])
    ax = vis.plot_similarity_matrix(sim, ["a", "b"], ["c", "d"])
    assert np.array_equal(ax.collections[0].get_offsets()[:, 0], [0, 1])
    ax = vis.plot_score_histograms(np.array([0.0, 1.0, 2.0, 3.0]), [0, 0, 1, 1], bins=4)
    assert sum(p.get_height() for p in ax.patches) == 4
