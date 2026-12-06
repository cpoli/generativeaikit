import numpy as np
import pytest

from generativeaikit.tools import (
    HNSW,
    HyperplaneLSH,
    ProductQuantizer,
    SearchResult,
    exact_search,
    hnsw_levels,
    kmeans,
    lsa,
    recall_at_k,
    success_at_k,
    tfidf_matrix,
)
from generativeaikit.tools.utils import shakespeare_passages

RNG = np.random.default_rng(0)
X = RNG.normal(size=(400, 16))
Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
Q = RNG.normal(size=(20, 16))


def test_exact_search_matches_argsort_and_rejects_bad_metric():
    r = exact_search(X, Q, k=5, metric="l2")
    d = ((Q[:, None] - X[None]) ** 2).sum(-1)
    assert (r.ids == np.argsort(d, axis=1)[:, :5]).all()
    assert np.allclose(-r.scores, np.sort(d, axis=1)[:, :5])
    assert (r.n_scored == 400).all()
    ip = exact_search(X, Q, k=3)
    assert (ip.ids == np.argsort(-(Q @ X.T), axis=1)[:, :3]).all()
    with pytest.raises(ValueError, match="metric"):
        exact_search(X, Q, metric="cos")


def test_recall_and_success_metrics():
    truth = exact_search(X, Q, k=5)
    assert recall_at_k(truth, truth) == 1.0
    m = success_at_k(truth.ids, truth.ids[:, 2], ks=(1, 3))
    assert m.success.tolist() == [0.0, 1.0]
    assert abs(m.mrr - 1 / 3) < 1e-12


def test_lsh_collision_probability_is_one_minus_angle_over_pi():
    # Charikar 2002: P[bit agrees] = 1 - theta / pi.
    lsh = HyperplaneLSH(n_bits=1, n_tables=4000, seed=1).fit(Xn[:2])
    a, b = Xn[0], Xn[1]
    theta = np.arccos(a @ b)
    keys = lsh.hash(np.stack([a, b]))
    assert abs((keys[:, 0] == keys[:, 1]).mean() - (1 - theta / np.pi)) < 0.03


def test_lsh_recall_grows_with_tables_and_work_stays_below_brute_force():
    truth = exact_search(Xn, Q, k=10)
    rec = []
    for t in (1, 4, 16):
        r = HyperplaneLSH(n_bits=6, n_tables=t, seed=0).fit(Xn).search(Q, k=10)
        rec.append(recall_at_k(r, truth))
    assert rec[0] < rec[1] < rec[2]
    assert r.n_scored.mean() < 400


def test_lsh_errors_and_padding():
    with pytest.raises(ValueError, match="62"):
        HyperplaneLSH(n_bits=63)
    lsh = HyperplaneLSH(n_bits=4)
    with pytest.raises(RuntimeError):
        lsh.hash(X)
    with pytest.raises(RuntimeError):
        lsh.search(Q)
    r = HyperplaneLSH(n_bits=20, n_tables=1).fit(X[:5]).search(-X[:1] * 0 + 1e3, k=3)
    assert r.ids.shape == (1, 3) and r.n_scored[0] <= 5
    padded = r.ids[0] == -1
    assert np.isinf(r.scores[0][padded]).all()


def test_kmeans_separates_clusters_and_validates():
    pts = np.concatenate([RNG.normal(size=(30, 2)) * 0.1, RNG.normal(size=(30, 2)) * 0.1 + 5])
    C, a = kmeans(pts, 2, seed=0)
    assert len(set(a[:30].tolist())) == 1 and len(set(a[30:].tolist())) == 1
    assert a[0] != a[-1]
    with pytest.raises(ValueError, match="at most"):
        kmeans(pts, 61)
    same, _ = kmeans(np.zeros((4, 2)), 3, seed=0)  # degenerate seeding: all distances zero
    assert np.allclose(same, 0)


def test_pq_is_exact_when_every_vector_is_a_centroid():
    small = X[:12]
    pq = ProductQuantizer(m=4, k_sub=12, seed=0).fit(small)
    assert np.allclose(pq.decode(pq.encode(small)), small)
    r = pq.search(Q, k=3)
    assert (r.ids == exact_search(small, Q, k=3, metric="l2").ids).all()


def test_pq_asymmetric_distance_equals_distance_to_reconstruction():
    pq = ProductQuantizer(m=4, k_sub=16, seed=0).fit(X)
    rec = pq.decode(pq.codes)
    d = ((Q[:, None] - rec[None]) ** 2).sum(-1)
    assert np.allclose(pq.distances(Q), d)
    assert pq.code_bytes == 2.0
    assert recall_at_k(pq.search(Q, 10), exact_search(X, Q, 10, "l2")) > 0.2


def test_pq_errors():
    pq = ProductQuantizer(m=3)
    with pytest.raises(RuntimeError):
        pq.encode(X)
    with pytest.raises(ValueError, match="divisible"):
        pq.fit(X)


def test_hnsw_levels_are_geometric():
    lv = hnsw_levels(200_000, 4, seed=0)
    for level in (1, 2):
        assert abs((lv >= level).mean() - 4.0**-level) < 0.005


def test_hnsw_recall_rises_with_ef_at_less_work():
    h = HNSW(M=8, ef_construction=40, seed=0).add(Xn[:200]).add(Xn[200:])
    truth = exact_search(Xn, Q, k=10, metric="l2")
    low = h.search(Q, k=10, ef=10)
    high = h.search(Q, k=10, ef=80)
    assert recall_at_k(low, truth) <= recall_at_k(high, truth)
    assert recall_at_k(high, truth) > 0.9
    assert low.n_scored.mean() < high.n_scored.mean() < 400
    assert max(len(n) for n in h.graph[0]) <= 16


def test_hnsw_errors_and_tiny_index():
    with pytest.raises(RuntimeError, match="empty"):
        HNSW().search(Q)
    h = HNSW(M=2).add(X[:2])
    with pytest.raises(ValueError, match="dimension"):
        h.add(np.zeros((1, 3)))
    r = h.search(X[:1], k=3, ef=1)
    assert r.ids[0, :2].tolist() == [0, 1] and r.ids[0, 2] == -1


def test_ann_on_shakespeare_lsa_vectors():
    Z = lsa(tfidf_matrix(shakespeare_passages(max_passages=500), 500)[0], 32)
    queries = Z[:30] + 0.05 * np.random.default_rng(1).normal(size=(30, 32))
    truth = exact_search(Z, queries, k=5, metric="l2")
    r = HNSW(M=8, ef_construction=40).add(Z).search(queries, k=5, ef=40)
    assert recall_at_k(r, truth) > 0.9
    assert isinstance(r, SearchResult)


def test_hnsw_layer_search_trims_a_wide_entry_set():
    h = HNSW(M=4, seed=0).add(X[:50])
    out = h._search_layer(X[0], list(range(10)), 3, 0)
    assert out[0] == 0 and len(out) == 3
