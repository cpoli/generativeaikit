"""BERTScore with PPMI-SVD embeddings."""

from collections import Counter

import numpy as np
import pytest

from generativeaikit import datasets
from generativeaikit import evaluation as ev
from generativeaikit.evaluation.utils import words

EMB = ev.cooccurrence_embeddings(datasets.shakespeare("train")[:100000], vocab_size=300, dim=16)


def _toy():
    vec = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
    return ev.WordEmbeddings(("a", "b", "c"), vec)


def test_embeddings_are_unit_rows_sorted_by_frequency():
    assert EMB.vectors.shape == (300, 16)
    assert np.allclose(np.linalg.norm(EMB.vectors, axis=1), 1)
    counts = Counter(words(datasets.shakespeare("train")[:100000]))
    assert EMB.words[0] == counts.most_common(1)[0][0]
    assert [counts[w] for w in EMB.words] == sorted((counts[w] for w in EMB.words), reverse=True)
    with pytest.raises(ValueError, match="dim"):
        ev.cooccurrence_embeddings("a b a b", vocab_size=2, dim=3)


def test_greedy_matching_by_hand():
    emb = _toy()
    s = ev.bertscore(["a", "c"], ["b"], emb)
    # each candidate's best match is b: cos(a,b)=.6, cos(c,b)=.8; the reference's best is .8
    assert abs(s.precision - 0.7) < 1e-12 and abs(s.recall - 0.8) < 1e-12
    assert abs(s.f1 - 2 * 0.7 * 0.8 / 1.5) < 1e-12
    w = {"a": 2.0, "c": 1.0}
    assert abs(ev.bertscore(["a", "c"], ["b"], emb, idf=w).precision - (2 * 0.6 + 0.8) / 3) < 1e-12


def test_identity_symmetry_and_oov():
    c, r = ["my", "lord", "the", "king"], ["the", "good", "king"]
    assert abs(ev.bertscore(c, c, EMB).f1 - 1) < 1e-12
    a, b = ev.bertscore(c, r, EMB), ev.bertscore(r, c, EMB)
    assert abs(a.precision - b.recall) < 1e-12
    sim = ev.token_similarity(EMB, ["zyzzyva", "king"], ["zyzzyva", "qwerty"])
    assert sim[0, 0] == 1.0 and sim[0, 1] == 0.0 and sim[1, 1] == 0.0
    with pytest.raises(ValueError, match="non-empty"):
        ev.bertscore([], r, EMB)


def test_context_mixes_neighbours():
    toks = ["the", "king", "is", "dead"]
    plain = ev.token_similarity(EMB, toks, toks)
    mixed = ev.token_similarity(EMB, toks, toks, context=0.5)
    assert np.allclose(np.diag(mixed), 1) and not np.allclose(plain, mixed)
    assert np.allclose(
        ev.token_similarity(EMB, ["king"], ["lord"], context=0.5),
        ev.token_similarity(EMB, ["king"], ["lord"]),
    )


def test_idf_and_zero_f1():
    idf = ev.idf_weights([["a", "b"], ["a"], ["c"]])
    assert abs(idf["a"] - np.log(4 / 3)) < 1e-12 and abs(idf["c"] - np.log(2)) < 1e-12
    emb = ev.WordEmbeddings(("a", "c"), np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert ev.bertscore(["a"], ["c"], emb).f1 == 0.0
