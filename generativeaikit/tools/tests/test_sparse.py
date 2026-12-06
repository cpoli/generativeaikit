import numpy as np
import pytest

from generativeaikit.tools import Corpus, build_index, lsa, sparse_search, tfidf_matrix, top_k
from generativeaikit.tools.utils import known_item_queries, shakespeare_passages

DOCS = (("a", "b", "b"), ("a", "c"), ("c", "c", "c", "d", "e"))
CORPUS = Corpus(tuple(" ".join(d) for d in DOCS), DOCS)


def test_index_postings_and_document_frequencies():
    idx = build_index(CORPUS)
    a, c = idx.vocab["a"], idx.vocab["c"]
    assert idx.docs[idx.indptr[a] : idx.indptr[a + 1]].tolist() == [0, 1]
    assert idx.tf[idx.indptr[c] : idx.indptr[c + 1]].tolist() == [1, 3]
    assert idx.df.tolist() == [2, 1, 2, 1, 1]
    assert idx.doc_len.tolist() == [3, 2, 5]
    assert idx.idf("zzz") == 0.0
    assert abs(idx.idf("b") - np.log(3)) < 1e-12
    assert abs(idx.idf("b", "bm25") - np.log(1 + 2.5 / 1.5)) < 1e-12


def test_bm25_matches_the_closed_form():
    idx = build_index(CORPUS)
    s, touched = idx.scores(["c", "zzz"], "bm25", k1=1.2, b=0.75)
    avg = 10 / 3
    idf = np.log(1 + 1.5 / 2.5)
    expect = [
        0.0,
        idf * 1 * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 2 / avg)),
        idf * 3 * 2.2 / (3 + 1.2 * (0.25 + 0.75 * 5 / avg)),
    ]
    assert np.allclose(s, expect) and touched == 2


def test_bm25_limits_k1_zero_is_binary_and_b_zero_ignores_length():
    idx = build_index(CORPUS)
    s0, _ = idx.scores(["c"], "bm25", k1=0.0)
    assert np.allclose(s0[1:], idx.idf("c", "bm25"))
    sb, _ = idx.scores(["c"], "bm25", b=0.0)
    assert np.allclose(sb[2], idx.idf("c", "bm25") * 3 * 2.2 / (3 + 1.2))


def test_coordination_idf_and_tfidf_cosine():
    idx = build_index(CORPUS)
    assert idx.scores(["a", "b", "b"], "coordination")[0].tolist() == [2, 1, 0]
    s, _ = idx.scores(["a", "b"], "idf")
    assert np.allclose(s, [np.log(1.5) + np.log(3), np.log(1.5), 0])
    s, _ = idx.scores(["b", "d"], "tf-idf")
    terms = sorted(idx.vocab, key=idx.vocab.get)
    idf = np.log(3 / idx.df)
    D = np.array([[d.count(t) * idf[j] for j, t in enumerate(terms)] for d in DOCS])
    q = np.array([(t in ("b", "d")) * idf[j] for j, t in enumerate(terms)])
    assert np.allclose(s, D @ q / (np.linalg.norm(D, axis=1) * np.linalg.norm(q)))
    assert idx.scores(["zzz"], "tf-idf")[0].tolist() == [0, 0, 0]


def test_errors():
    idx = build_index(CORPUS)
    with pytest.raises(ValueError, match="weighting"):
        idx.scores(["a"], "lm")
    with pytest.raises(ValueError, match="k1"):
        idx.scores(["a"], k1=-1.0)
    with pytest.raises(ValueError, match="empty"):
        build_index(Corpus((), ()))
    with pytest.raises(ValueError, match="dim"):
        lsa(np.ones((3, 2)), 3)


def test_top_k_breaks_ties_by_index_and_search_pads_nothing():
    ids, s = top_k(np.array([3.0, 1.0, 3.0]), 5)
    assert ids.tolist() == [[0, 2, 1]] and s.tolist() == [[3, 3, 1]]
    r = sparse_search(build_index(CORPUS), [["e"], ["zzz"]], k=2)
    assert r.ids[0, 0] == 2 and r.n_scored.tolist() == [1, 0]


def test_bm25_beats_coordination_on_known_item_queries():
    corpus = shakespeare_passages(max_passages=400)
    idx = build_index(corpus)
    queries, targets = known_item_queries(corpus, 100, 3, seed=0)
    hit = {}
    for w in ("coordination", "bm25"):
        r = sparse_search(idx, queries, k=1, weighting=w)
        hit[w] = np.mean(r.ids[:, 0] == targets)
    assert hit["bm25"] > hit["coordination"] + 0.05
    assert hit["bm25"] > 0.6


def test_tfidf_matrix_rows_are_unit_and_lsa_preserves_full_rank_geometry():
    X, terms = tfidf_matrix(CORPUS, n_terms=4)
    assert len(terms) == 4 and X.shape == (3, 4)
    assert np.allclose(np.linalg.norm(X, axis=1), 1)
    Z = lsa(X, 3)
    assert np.allclose(Z @ Z.T, X @ X.T)
    assert np.allclose(lsa(np.zeros((2, 2)), 1), 0)
