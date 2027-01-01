"""Smoothing models: normalization, hand-computed values and known orderings."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import ngrams as ng

V = 5
IDS = np.array([0, 1, 2, 1, 0, 2, 2, 1, 0, 1, 1, 2, 0, 0, 1, 3, 1, 2, 0, 1, 2, 2, 3, 0, 1, 1])
HELD = np.array([0, 1, 2, 2, 1, 0, 1, 3, 2, 1, 0])

NORMALIZED = {
    "additive": lambda: ng.additive(IDS, V, 3, 0.5),
    "good_turing": lambda: ng.good_turing_model(IDS, V, 2),
    "jelinek_mercer": lambda: ng.jelinek_mercer(IDS, HELD, V, 3, iterations=5),
    "katz": lambda: ng.katz(IDS, V, 3),
    "katz_k1": lambda: ng.katz(IDS, V, 2, k=1),
    "kneser_ney": lambda: ng.kneser_ney(IDS, V, 3, modified=False),
    "witten_bell": lambda: ng.witten_bell(IDS, V, 3),
    "absolute_discounting": lambda: ng.absolute_discounting(IDS, V, 3),
    "modified_kneser_ney": lambda: ng.kneser_ney(IDS, V, 3),
}


def _all_contexts(order):
    grid = np.stack(np.meshgrid(*[np.arange(V)] * (order - 1), indexing="ij"), -1)
    return grid.reshape(-1, order - 1)


@pytest.mark.parametrize("name", NORMALIZED)
def test_every_context_sums_to_one(name):
    model = NORMALIZED[name]()
    for h in _all_contexts(model.order):  # seen and unseen contexts
        p = model.prob(np.repeat(h[None], V, 0), np.arange(V))
        assert (p > 0).all()
        assert abs(p.sum() - 1) < 1e-10


@settings(max_examples=25, deadline=None)
@given(st.lists(st.integers(0, 3), min_size=12, max_size=40))
def test_kneser_ney_and_katz_normalize_on_random_streams(ids):
    arr = np.array(ids)
    for model in (ng.kneser_ney(arr, 4, 2), ng.katz(arr, 4, 2)):
        for h in range(4):
            p = model.prob(np.full((4, 1), h), np.arange(4))
            assert abs(p.sum() - 1) < 1e-10


def test_additive_by_hand():
    model = ng.additive(np.array([0, 1, 0, 1]), 3, 2, k=1.0)
    # c(0,1) = 2, c(0) as a context = 2: (2 + 1) / (2 + 3) and (0 + 1) / 5.
    p = model.prob(np.array([[0], [0], [2]]), np.array([1, 2, 0]))
    assert np.allclose(p, [0.6, 0.2, 1 / 3])
    with pytest.raises(ValueError):
        ng.additive(IDS, V, 2, k=0.0)


def test_good_turing_against_hand_formula():
    # N1 = 3, N2 = 2, N3 = 1, N = 10.
    est = ng.good_turing(np.array([1, 1, 1, 2, 2, 3]))
    assert est.r.tolist() == [1, 2, 3] and est.n_r.tolist() == [3, 2, 1]
    assert abs(est.p0 - 0.3) < 1e-12
    assert abs((est.n_r * est.r_star).sum() / 10 - 0.7) < 1e-12
    # Z_r = N_r / (0.5 (next - prev)); the last "next" is extrapolated to 2 * 3 - 2 = 4.
    z = np.array([3 / 1, 2 / 1, 1 / 1])
    slope, intercept = np.polyfit(np.log([1, 2, 3]), np.log(z), 1)
    assert abs(est.slope - slope) < 1e-12 and abs(est.intercept - intercept) < 1e-12


def test_good_turing_uses_turing_estimate_when_reliable():
    rng = np.random.default_rng(0)
    counts = rng.zipf(1.6, size=4000)
    est = ng.good_turing(counts[counts < 10_000])
    # For r = 1 with plenty of data the Turing estimate (r+1)N2/N1 is chosen, before renormalizing.
    turing = 2 * est.n_r[1] / est.n_r[0]
    scale = (1 - est.p0) * est.n_r @ est.r / (est.n_r * est.r_star).sum()
    assert abs(est.r_star[0] / turing - 1) < 0.2 * scale + 0.2
    assert np.all(np.diff(est.r_star) > -1e-9)


@pytest.mark.parametrize(
    ("counts", "match"),
    [([2, 3], "once"), ([1, 1], "two distinct"), ([0, 1], "positive"), ([], "positive")],
)
def test_good_turing_errors(counts, match):
    with pytest.raises(ValueError, match=match):
        ng.good_turing(np.array(counts, dtype=np.int64))


def test_good_turing_model_never_exceeds_raw_counts():
    model = ng.good_turing_model(IDS, V, 2)
    level = model.levels[0]
    table = ng.count_ngrams(IDS, 2, V).tables[1]
    stats = ng.context_stats(table, V)
    assert (level.values <= table.counts / np.repeat(stats.totals, stats.types) + 1e-12).all()


def test_good_turing_model_full_context_has_no_backoff():
    ids = np.array([0, 0, 0, 1, 0, 1, 1, 0, 0])  # context 0 sees both words
    model = ng.good_turing_model(ids, 2, 2)
    assert model.levels[0].weights[0] == 0.0


def test_jelinek_mercer_weights_track_predictability():
    det = np.array([0, 1, 2, 3, 4] * 10)
    model = ng.jelinek_mercer(det, det[:20], V, 2, iterations=30)
    # A deterministic stream puts almost all weight on the bigram.
    assert model.levels[1].weights[0] < 0.05
    noisy = np.random.default_rng(1).integers(0, V, 200)
    model = ng.jelinek_mercer(noisy[:150], noisy[150:], V, 2, iterations=30)
    assert model.levels[1].weights[0] > 0.5
    with pytest.raises(ValueError, match="heldout"):
        ng.jelinek_mercer(IDS, np.array([0]), V, 2)


def test_jelinek_mercer_em_does_not_decrease_heldout_likelihood():
    lls = [
        ng.log_probs(ng.jelinek_mercer(IDS, HELD, V, 3, iterations=i), HELD).sum()
        for i in (1, 2, 4, 8)
    ]
    assert all(b >= a - 1e-9 for a, b in zip(lls, lls[1:], strict=False))


def test_katz_discounts_and_fallbacks():
    table = ng.NGramTable(1, np.arange(10), np.array([1, 1, 1, 1, 2, 2, 3, 4, 6, 9]))
    d = ng.systems.smoothing._katz_discounts(table, 2)
    # A = 3 * N3 / N1 = 3/4; r=1: r* = 2*2/4 = 1, (1 - 3/4)/(1 - 3/4) = 1 -> invalid, falls back.
    assert abs(d[1] - 0.5) < 1e-12
    no_singletons = ng.NGramTable(1, np.arange(2), np.array([2, 3]))
    assert ng.systems.smoothing._katz_discounts(no_singletons, 3).tolist() == [1, 1, 1, 1]
    big = ng.NGramTable(1, np.arange(4), np.array([1, 3, 3, 3]))  # A = 3 * 3 / 1 >= 1
    assert ng.systems.smoothing._katz_discounts(big, 2)[1] == 0.5
    valid = ng.NGramTable(1, np.arange(14), np.array([1] * 8 + [2] * 4 + [3] * 2))
    d = ng.systems.smoothing._katz_discounts(valid, 1)
    # A = 2 * 4 / 8 = 1; with k = 2: A = 3 * 2 / 8, r* = 1, d1 = (1 - .75) / .25 = 1 -> fallback.
    assert d[1] == 0.5
    good = ng.NGramTable(1, np.arange(15), np.array([1] * 10 + [2] * 3 + [3] * 1 + [5]))
    d = ng.systems.smoothing._katz_discounts(good, 2)
    a = 3 * 1 / 10
    assert abs(d[1] - (2 * 3 / 10 - a) / (1 - a)) < 1e-12
    with pytest.raises(ValueError):
        ng.katz(IDS, V, 2, k=0)


def test_katz_context_with_only_frequent_ngrams_keeps_mass():
    ids = np.array([0, 1] * 12 + [2, 1, 3, 4, 2, 4, 3, 1])  # context 0 is always followed by 1
    model = ng.katz(ids, V, 2, k=2)
    p = model.prob(np.zeros((V, 1), dtype=np.int64), np.arange(V))
    assert (p > 0).all() and abs(p.sum() - 1) < 1e-10


def test_kneser_ney_discounts():
    t = ng.NGramTable(1, np.arange(7), np.array([1, 1, 1, 1, 2, 3, 4]))
    y = 4 / 6
    expected = [1 - 2 * y * 1 / 4, 2 - 3 * y * 1 / 1, 3 - 4 * y * 1 / 1]
    assert np.allclose(ng.kneser_ney_discounts(t), np.clip(expected, 0, [1, 2, 3]))
    sparse = ng.NGramTable(1, np.arange(2), np.array([5, 6]))  # N1 = N2 = 0
    assert np.allclose(ng.kneser_ney_discounts(sparse), [0.5, 1.0, 1.5])
    assert ng.systems.smoothing._single_discount(sparse) == 0.5


def test_kneser_ney_uses_continuation_counts():
    # "z" (id 2) is frequent but follows only "y" (id 1); id 3 follows many words.
    ids = np.array([1, 2] * 8 + [0, 3, 1, 3, 4, 3, 2, 3, 0, 4])
    kn = ng.kneser_ney(ids, V, 2)
    add = ng.additive(ids, V, 2, 0.01)
    h = np.full((2, 1), 4)  # after "4", which never precedes 2 or 3 twice
    assert kn.prob(h, np.array([3]))[0] > kn.prob(h, np.array([2]))[0]
    assert kn.name == "modified Kneser-Ney" and ng.kneser_ney(ids, V, 2, False).name == "Kneser-Ney"
    assert add.prob(h, np.array([2]))[0] > 0


def test_stupid_backoff_scores():
    model = ng.stupid_backoff(np.array([0, 1, 0, 1]), 3, 2)
    p = model.prob(np.array([[0], [0], [2]]), np.array([1, 0, 2]))
    # c(0,1)/c(0) = 1; unseen (0,0): 0.4 * c(0)/4; unseen word 2 after unseen 2: 0.4 * 0.4 / 3.
    assert np.allclose(p, [1.0, 0.2, 0.16 / 3])
    with pytest.raises(ValueError):
        ng.stupid_backoff(IDS, V, 2, alpha=1.5)


def test_decode_inverts_encode():
    rows = np.array([[1, 2, 0], [4, 4, 4]])
    assert ng.decode_ngrams(ng.encode_ngrams(rows, V), 3, V).tolist() == rows.tolist()


def test_compare_smoothing():
    train = np.random.default_rng(3).integers(0, V, 60)
    cmp = ng.compare_smoothing(train, HELD, V, 2, fractions=(0.5, 1.0))
    assert cmp.methods == tuple(ng.SMOOTHING_METHODS)
    assert cmp.train_sizes.tolist() == [30, 60]
    assert cmp.perplexity.shape == (len(ng.SMOOTHING_METHODS), 2)
    assert np.isfinite(cmp.perplexity).all() and (cmp.perplexity > 1).all()
    with pytest.raises(ValueError, match="unknown"):
        ng.compare_smoothing(train, HELD, V, 2, methods=["nope"])


def test_witten_bell_bigram_by_hand():
    # After 0: counts {1: 2, 2: 1}, so n = 3 and t = 2; unigrams: n = 7, t = 3, V = 4.
    ids = np.array([0, 1, 0, 1, 0, 2, 1])
    p2 = (1 + 3 / 4) / (7 + 3)
    model = ng.witten_bell(ids, 4, 2)
    assert np.isclose(model.prob(np.array([[0]]), np.array([2]))[0], (1 + 2 * p2) / 5, rtol=1e-6)


def test_absolute_discounting_matches_kneser_ney_at_order_one():
    a, b = ng.absolute_discounting(IDS, V, 1), ng.kneser_ney(IDS, V, 1, modified=False)
    none, every = np.zeros((V, 0), dtype=int), np.arange(V)
    assert np.allclose(a.prob(none, every), b.prob(none, every), rtol=1e-6)


@pytest.mark.parametrize("discount", [0.0, 1.5])
def test_absolute_discounting_rejects_bad_discount(discount):
    with pytest.raises(ValueError, match="discount"):
        ng.absolute_discounting(IDS, V, 2, discount)
