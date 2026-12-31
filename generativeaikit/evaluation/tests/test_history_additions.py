"""Tests for the seven later history entries."""

import numpy as np
import pytest

from generativeaikit import evaluation as ev


# Brier score ---------------------------------------------------------------------------
def test_brier_decomposition_adds_up_and_is_half_the_two_class_score():
    rng = np.random.default_rng(0)
    f = np.round(rng.random(500), 1)
    y = (rng.random(500) < f).astype(np.int64)
    d = ev.brier_decomposition(f, y)
    assert np.isclose(d.score, d.reliability - d.resolution + d.uncertainty, rtol=1e-6)
    assert np.isclose(ev.brier_score(np.stack([1 - f, f], 1), y), 2 * d.score, rtol=1e-6)
    assert d.counts.sum() == 500


@pytest.mark.parametrize(("rule", "best"), [("brier", 0.3), ("log", 0.3), ("absolute", 0.05)])
def test_only_proper_rules_reward_the_true_belief(rule, best):
    reports = np.linspace(0.05, 0.95, 19)
    assert np.isclose(reports[ev.expected_penalty(reports, 0.3, rule).argmin()], best)


def test_expected_penalty_rejects_unknown_rule():
    with pytest.raises(ValueError, match="rule must be"):
        ev.expected_penalty(np.array([0.5]), 0.5, "cubic")


# Guessing game -------------------------------------------------------------------------
def test_guess_ranks_match_the_conditional_distribution_and_decode():
    model = ev.fit_char_ngram("the cat sat on the mat and the rat ran", order=4)
    text = "that cat ran on the hat"
    ranks = ev.guess_ranks(model, text)
    for i, c in enumerate(text):
        p = ev.conditional_distribution(model, text[:i])
        j = model.vocab.index(c)
        assert ranks[i] == 1 + (p > p[j]).sum() + (p[:j] == p[j]).sum()
    assert ev.text_from_ranks(model, ranks) == text


def test_guessing_bounds_bracket_a_known_entropy():
    p = np.array([0.6, 0.25, 0.1, 0.05])
    ranks = np.repeat(np.arange(1, 5), (p * 1000).astype(int))
    bounds = ev.guessing_bounds(ranks, 4)
    assert np.isclose(bounds.upper, -(p * np.log2(p)).sum(), rtol=1e-6)
    assert 0 < bounds.lower < bounds.upper
    uniform = ev.guessing_bounds(np.arange(1, 9), 8)
    assert np.allclose([uniform.lower, uniform.upper], 3.0, rtol=1e-6)


def test_guessing_rejects_impossible_ranks():
    model = ev.fit_char_ngram("abc", order=2)
    with pytest.raises(ValueError, match="ranks must lie"):
        ev.text_from_ranks(model, np.array([4]))
    with pytest.raises(ValueError, match="non-empty"):
        ev.guessing_bounds(np.array([0]), 3)


# Cohen's kappa -------------------------------------------------------------------------
def test_kappa_extremes():
    a = np.array([0, 1, 2, 0, 1, 2])
    assert np.isclose(ev.cohen_kappa(a, a, 3).kappa, 1.0, rtol=1e-6)
    x, y = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    assert np.isclose(ev.cohen_kappa(x, y, 2).kappa, 0.0, atol=1e-12)
    assert np.isclose(ev.cohen_kappa(x, 1 - x, 2).kappa, -1.0, rtol=1e-6)


def test_kappa_rejects_undefined_cases():
    with pytest.raises(ValueError, match="undefined"):
        ev.cohen_kappa(np.array([0, 0]), np.array([0, 0]), 2)
    with pytest.raises(ValueError, match="at least one item"):
        ev.kappa_from_table(np.zeros((2, 2), dtype=np.int64))
    with pytest.raises(ValueError, match="labels must lie"):
        ev.agreement_table(np.array([0, 2]), np.array([0, 1]), 2)


def test_simulated_annotators_agree_as_often_as_predicted():
    a, b = ev.simulate_annotators(50_000, 0.9, (0.9, 0.8), seed=0)
    assert np.isclose((a == b).mean(), 0.9 * 0.8 + 0.1 * 0.2, atol=0.01)


# Precision and recall ------------------------------------------------------------------
def test_precision_recall_curve_matches_each_threshold_with_ties():
    scores = np.array([0.9, 0.7, 0.7, 0.4, 0.1])
    relevant = np.array([True, False, True, False, True])
    curve = ev.precision_recall_curve(scores, relevant)
    assert len(curve.thresholds) == 4
    for t, p, r in zip(curve.thresholds, curve.precision, curve.recall, strict=True):
        assert np.allclose(ev.precision_recall(scores >= t, relevant), (p, r), rtol=1e-6)
    assert np.isclose(ev.average_precision(curve), (1 + 2 / 3 + 3 / 5) / 3, rtol=1e-6)


def test_f_measure_weights_and_edge_cases():
    assert np.isclose(ev.f_measure(0.5, 0.8, beta=1e-4), 0.5, rtol=1e-6)
    assert np.isclose(ev.f_measure(0.5, 0.8, beta=1e4), 0.8, rtol=1e-6)
    assert ev.f_measure(0.0, 0.0) == 0.0
    none = np.zeros(3, dtype=bool)
    assert ev.precision_recall(none, ~none) == (1.0, 0.0)
    with pytest.raises(ValueError, match="at least one"):
        ev.precision_recall(~none, none)
    with pytest.raises(ValueError, match="at least one"):
        ev.precision_recall_curve(np.zeros(3), none)


# Bootstrap -----------------------------------------------------------------------------
def test_summed_statistics_reproduce_bleu():
    refs = [f"the {a} dog saw a {b} cat today".split() for a in "xyz" for b in "uvw"]
    cands = ev.corrupt_sentences(refs, 0.2, seed=0)
    cands[0] = cands[0][:-2]
    got = ev.bleu_from_statistics(ev.bleu_statistics(cands, refs).sum(0))
    assert np.isclose(got, ev.bleu(cands, [[r] for r in refs]).score, rtol=1e-6)
    assert ev.bleu_from_statistics(ev.bleu_statistics([["a"]], [["b"]]).sum(0)) == 0.0
    with pytest.raises(ValueError, match="same non-zero length"):
        ev.bleu_statistics([], [])


def test_bootstrap_interval_matches_the_normal_one_for_a_mean():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.1, 1, (400, 1)), rng.normal(0, 1, (400, 1))
    t = ev.paired_bootstrap(a, b, lambda s: s[..., 0] / 400, samples=4000, seed=1)
    half = 1.96 * (a - b).std() / 20
    assert np.isclose(t.difference, (a - b).mean(), rtol=1e-6)
    assert np.allclose(t.interval, (t.difference - half, t.difference + half), atol=0.02)
    assert np.isclose(t.win_rate, (t.differences > 0).mean(), rtol=1e-6)


# Annotation artifacts ------------------------------------------------------------------
def test_pair_features_join_premise_and_hypothesis_words():
    features = ev.pair_features("rain fell rain", "no snow")
    assert features == ["fell|no", "fell|snow", "no", "rain|no", "rain|snow", "snow"]


def test_nli_labels_follow_from_the_premise():
    for artifact in (0.0, 1.0):
        data = ev.nli_dataset(300, artifact, seed=0)
        for p, h, y in zip(data.premises, data.hypotheses, data.labels, strict=True):
            fact = h.split(" is ", 1)[1].removesuffix(" for a friend")
            stated = fact in p
            if h.startswith("nobody"):
                assert stated and y == 2
            else:
                assert stated == (y == 0)


def test_hypothesis_alone_is_chance_without_habits_and_perfect_with_them():
    for artifact, low, high in ((0.0, 0.28, 0.39), (1.0, 0.999, 1.0)):
        train, test = (ev.nli_dataset(2000, artifact, seed=s) for s in (0, 1))
        model = ev.fit_naive_bayes([h.split() for h in train.hypotheses], train.labels, 3)
        scores = ev.naive_bayes_scores(model, [h.split() for h in test.hypotheses])
        assert low <= (scores.argmax(1) == test.labels).mean() <= high


def test_naive_bayes_ignores_unseen_features_and_pmi_finds_the_cue():
    model = ev.fit_naive_bayes([["a"], ["b"], ["b"]], np.array([0, 1, 1]), 2)
    assert np.allclose(ev.naive_bayes_scores(model, [["zzz"]])[0], model.log_prior, rtol=1e-6)
    data = ev.nli_dataset(2000, 0.5, seed=0)
    pmi = ev.artifact_pmi(data.hypotheses, data.labels, 3)
    assert max(pmi, key=lambda w: pmi[w][2]) == "nobody"


# Length control ------------------------------------------------------------------------
def test_length_control_moves_a_verbose_model_towards_the_fair_rate():
    s = ev.simulate_length_study(10_000, 0.0, 2.0, length_bias=1.0, seed=0)
    fit = ev.length_controlled_win_rate(s.wins, s.lengths, s.baseline)
    assert np.isclose(s.fair_win_rate, 0.5, rtol=1e-6)
    assert fit.win_rate > 0.62 and abs(fit.controlled_win_rate - 0.5) < 0.07
    assert fit.length_effect > 0.5
    assert np.isclose(fit.controlled_win_rate, 1 / (1 + np.exp(-fit.quality)), rtol=1e-6)


def test_length_control_recovers_its_own_model():
    rng = np.random.default_rng(0)
    base, ours = rng.uniform(50, 300, (2, 100_000))
    x = ev.length_feature(ours, base)
    wins = rng.random(len(x)) < 1 / (1 + np.exp(-(0.5 + 1.2 * x)))
    fit = ev.length_controlled_win_rate(wins, ours, base)
    assert np.allclose([fit.quality, fit.length_effect], [0.5, 1.2], atol=0.04)


def test_length_feature_without_spread():
    same = np.full(3, 100.0)
    assert np.allclose(ev.length_feature(same, same), 0.0, atol=1e-12)
