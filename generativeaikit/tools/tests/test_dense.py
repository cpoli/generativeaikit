import numpy as np
import pytest

from generativeaikit import neural
from generativeaikit.tools import (
    ColBERT,
    Corpus,
    DualEncoder,
    QueryPassagePairs,
    build_index,
    dense_search,
    in_batch_loss,
    lexical_gap_pairs,
    sparse_search,
    success_at_k,
    train_retriever,
)
from generativeaikit.tools.utils import shakespeare_passages

CORPUS = shakespeare_passages()


def _split(p, n_train):
    tr = QueryPassagePairs(
        p.queries[:n_train], p.passages[:n_train], p.query_terms[:n_train], p.n_vocab
    )
    return tr, p.queries[n_train:], p.passages[n_train:]


def test_pairs_replace_words_by_unseen_synonyms():
    p = lexical_gap_pairs(CORPUS, 100, replace=0.0, seed=1)
    assert (p.queries < p.n_vocab).all() and (p.queries >= 22).all()
    for q, row in zip(p.queries, p.passages, strict=False):
        assert set(q.tolist()) <= set(row.tolist())
    s = lexical_gap_pairs(CORPUS, 100, replace=1.0, seed=1)
    assert (s.queries == p.queries + p.n_vocab).all()
    assert all(t.endswith("~") for q in s.query_terms for t in q)
    with pytest.raises(ValueError, match="eligible"):
        lexical_gap_pairs(Corpus(("a b",), (("a", "b"),)), 1)


def test_colbert_score_is_maxsim():
    p = lexical_gap_pairs(CORPUS, 6, seed=0)
    m = ColBERT(p.n_vocab, 8)
    q, d = m.encode(p.queries).data, m.encode(p.passages).data
    expect = np.zeros((6, 6))
    for i in range(6):
        for j in range(6):
            sim = q[i][p.queries[i] > 0] @ d[j][p.passages[j] > 0].T
            expect[i, j] = sim.max(1).sum()
    assert np.allclose(m.score(p.queries, p.passages).data, expect)


def test_dual_encoder_vectors_are_unit_and_pooled_over_words():
    p = lexical_gap_pairs(CORPUS, 6, seed=0)
    m = DualEncoder(p.n_vocab, 8)
    v = m.encode(p.passages).data
    assert np.allclose(np.linalg.norm(v, axis=1), 1)
    shuffled = p.passages[:, ::-1].copy()
    assert np.allclose(m.encode(shuffled).data, v)  # a bag of words


@pytest.mark.parametrize("model", [DualEncoder, ColBERT])
def test_in_batch_loss_gradcheck(model):
    p = lexical_gap_pairs(CORPUS, 4, query_len=2, passage_len=6, max_vocab=40, skip_top=0)
    m = model(p.n_vocab, 4, temperature=0.5)
    w = m.emb.weight

    def fn(weight):
        m.emb.weight = weight
        return in_batch_loss(m, p.queries, p.passages)

    assert neural.gradcheck(fn, [w]).passed


def test_dense_retrievers_close_the_lexical_gap_that_defeats_bm25():
    p = lexical_gap_pairs(CORPUS, 1200, replace=1.0, max_vocab=200, seed=0)
    train, queries, passages = _split(p, 1000)
    docs = tuple(tuple(str(i) for i in row if i > 1) for row in passages)
    qs = [tuple(f"{i}~" for i in row) for row in queries]
    bm25 = sparse_search(build_index(Corpus(docs, docs)), qs, k=5)
    target = np.arange(len(queries))
    assert success_at_k(bm25.ids, target, (5,)).success[0] < 0.05  # nothing matches
    for model in (DualEncoder(p.n_vocab), ColBERT(p.n_vocab)):
        assert model.num_parameters() < 25_000
        res = train_retriever(model, train, 150, seed=0)
        assert res.losses[-1] < res.losses[0]
        r = dense_search(model, queries, passages, k=5, chunk=50)
        assert success_at_k(r.ids, target, (5,)).success[0] > 0.3


def test_validation():
    with pytest.raises(ValueError):
        DualEncoder(10, temperature=0.0)
    with pytest.raises(ValueError):
        ColBERT(10, temperature=-1.0)
