"""The hierarchical Pitman-Yor model against closed forms and the exact CRP table law."""

import numpy as np
import pytest

from generativeaikit import ngrams as ng
from generativeaikit.ngrams.systems.pitman_yor import _Hierarchy


def test_single_customer_closed_form():
    d, theta, V = 0.5, 1.0, 4
    fit = ng.hpylm(np.array([0]), V, 1, 0, discount=d, strength=theta, resample=False)
    root1 = (1 - d + (theta + d) / V) / (theta + 1)
    assert abs(fit.model.prob(np.zeros((1, 0)), np.array([0]))[0] - root1) < 1e-12
    # A bigram: the customer at context 0 opens a table and sends one customer to the root.
    fit = ng.hpylm(np.array([0, 1]), V, 2, sweeps=0, discount=d, strength=theta, resample=False)
    root = (1 - d + (theta + d) / V) / (theta + 1)
    expected = (1 - d + (theta + d) * root) / (theta + 1)
    assert abs(fit.model.prob(np.array([[0]]), np.array([1]))[0] - expected) < 1e-12
    assert fit.tables.tolist() == [2]


def _table_law(n, d, theta, V, observed):
    """The law of the table count for one word seen n times, one restaurant, uniform base.

    ``observed=False`` is sequential seating, each customer conditioned only on its
    own word; ``True`` is the exact posterior: the prior CRP law times ``V ** -t``.
    """
    dist = np.zeros(n + 1)
    dist[1] = 1.0
    for i in range(1, n):
        new = np.zeros(n + 1)
        for t in range(1, i + 1):
            if observed:  # the prior: a new table with probability (theta + d t) / (theta + i)
                p_new = (theta + d * t) / (theta + i)
            else:  # the new table must also draw this word from the base, 1 / V
                p_new = (theta + d * t) / V / (i - d * t + (theta + d * t) / V)
            new[t + 1] += dist[t] * p_new
            new[t] += dist[t] * (1 - p_new)
        dist = new
    if observed:
        dist = dist * float(V) ** -np.arange(n + 1)
        dist /= dist.sum()
    return dist


D, THETA, VOCAB, N = 0.6, 2.0, 2, 6
ZEROS = np.zeros(N, dtype=np.int64)


def test_initial_seating_follows_the_sequential_law():
    tables = [ng.hpylm(ZEROS, VOCAB, 1, 0, s, D, THETA, False).tables[0] for s in range(1500)]
    law = _table_law(N, D, THETA, VOCAB, observed=False)
    assert abs(np.mean(tables) - law @ np.arange(N + 1)) < 0.08


def test_gibbs_sweeps_converge_to_the_exact_posterior():
    law = _table_law(N, D, THETA, VOCAB, observed=True)
    for seed in (0, 1):
        tables = ng.hpylm(ZEROS, VOCAB, 1, 4000, seed, D, THETA, False).tables[200:]
        assert abs(tables.mean() - law @ np.arange(N + 1)) < 0.1
        assert abs((tables == 1).mean() - law[1]) < 0.03


def test_seating_invariants_and_normalization():
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 4, 60)
    h = _Hierarchy(4, 3, np.full(3, 0.5), np.ones(3), rng)
    for t in range(2, len(ids)):
        h.add(tuple(int(x) for x in ids[t - 2 : t]), int(ids[t]))
    for t in range(2, len(ids), 3):
        h.remove(tuple(int(x) for x in ids[t - 2 : t]), int(ids[t]))
    for r in h.restaurants.values():
        assert r.customers == sum(map(sum, r.tables.values()))
        assert r.n_tables == sum(map(len, r.tables.values()))
    # Every customer of a shorter context is a table of one of its children.
    for length in (0, 1):
        for u, r in h.restaurants.items():
            if len(u) != length:
                continue
            for w, sizes in r.tables.items():
                children = [
                    c for v, c in h.restaurants.items() if len(v) == length + 1 and v[1:] == u
                ]
                assert sum(sizes) == sum(len(c.tables.get(w, [])) for c in children)

    fit = ng.hpylm(ids, 4, 3, sweeps=2, seed=1)
    assert fit.discounts.shape == fit.strengths.shape == (3, 3) and fit.tables.shape == (3,)
    assert ((fit.discounts > 0) & (fit.discounts < 1)).all() and (fit.strengths > 0).all()
    for a in range(5):  # a context id 4 is never seen
        for b in range(4):
            p = fit.model.prob(np.full((4, 2), [min(a, 3), b]), np.arange(4))
            assert abs(p.sum() - 1) < 1e-12
    assert fit.model.name == "hierarchical Pitman-Yor"


def test_hpylm_beats_kneser_ney_on_a_patterned_stream():
    rng = np.random.default_rng(2)
    stream = np.where(rng.random(400) < 0.8, np.tile([0, 1, 2, 3], 100), rng.integers(0, 6, 400))
    fit = ng.hpylm(stream[:300], 6, 2, sweeps=3)
    assert ng.perplexity(fit.model, stream[300:]) < ng.perplexity(
        ng.kneser_ney(stream[:300], 6, 2, modified=False), stream[300:]
    )


def test_errors():
    with pytest.raises(ValueError, match="order"):
        ng.hpylm(np.array([0]), 3, 2)
    with pytest.raises(ValueError, match="discount"):
        ng.hpylm(np.array([0, 1]), 3, 1, discount=1.0)
    with pytest.raises(ValueError):
        ng.hpylm(np.array([0, 1]), 3, 1, strength=0.0)
    with pytest.raises(ValueError, match="lie in"):
        ng.hpylm(np.array([0, 3]), 3, 1)
