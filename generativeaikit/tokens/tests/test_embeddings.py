"""Tests for the static word embeddings: PPMI, LSA, C&W, word2vec, GloVe, fastText, debiasing."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import tokens
from generativeaikit.tokens.core.base import Embeddings
from generativeaikit.tokens.systems.cw import WindowScorer, cw_loss
from generativeaikit.tokens.systems.fasttext import FastText, char_ngrams, fnv1a
from generativeaikit.tokens.utils import sgns, text
from generativeaikit.tokens.utils.gradcheck import numerical_gradient


def _corpus(n: int = 300, seed: int = 0) -> list[str]:
    """Two word classes in their own frames: 'the {cat,dog} runs', 'a {owl,lark} sings'."""
    rng = np.random.default_rng(seed)
    out: list[str] = []
    for _ in range(n):
        if rng.random() < 0.5:
            out += ["the", str(rng.choice(["cat", "dog"])), "runs", "."]
        else:
            out += ["a", str(rng.choice(["owl", "lark"])), "sings", "."]
    return out


TOKS = _corpus()
VOCAB = tokens.build_vocab(TOKS)


def _same_class(e: Embeddings) -> None:
    assert e.nearest("cat", 1)[0][0] == "dog"
    assert e.nearest("owl", 1)[0][0] == "lark"


# ---------------------------------------------------------------- core results


def test_vocab_and_embeddings_methods() -> None:
    v = tokens.build_vocab(["b", "a", "b", "c"], max_size=2)
    assert v.words == ("b", "a") and len(v) == 2
    assert v.encode(["c", "a", "b"]).tolist() == [1, 0]
    e = Embeddings(("x", "y", "z"), np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 0.0]]))
    assert e.dim == 2 and e.vector("z").tolist() == [1.0, 0.0]
    assert np.allclose(e.unit()[0], [0.6, 0.8]) and np.allclose(e.unit()[1], 0.0)
    assert abs(e.similarity("x", "z") - 0.6) < 1e-12
    assert [w for w, _ in e.nearest("x", 2)] == ["z", "y"]
    with pytest.raises(KeyError):
        e.index("w")
    with pytest.raises(ValueError):
        Embeddings(("x",), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        Embeddings(("x",), np.zeros(2))


# ---------------------------------------------------------------- helpers


def test_text_helpers_and_gradcheck() -> None:
    assert "".join(text.pretokenize("a  b\nc", "whitespace")) == "a  b\nc"
    with pytest.raises(ValueError):
        text.pretokenize("a", "nope")
    x = np.array([[1.0, -2.0]])
    assert np.allclose(numerical_gradient(lambda: float((x**3).sum()), x), 3 * x**2)
    assert x.tolist() == [[1.0, -2.0]]  # restored
    assert text.word_tokens("Thou ART, o'er 3 hills") == ["thou", "art", "o'er", "hills"]


def test_negative_sampling_gradients() -> None:
    rng = np.random.default_rng(1)
    h, out = rng.normal(size=(3, 4)), rng.normal(size=(3, 6, 4))
    _, dh, dout = sgns.negative_sampling(h, out)
    assert np.allclose(dh, numerical_gradient(lambda: sgns.negative_sampling(h, out)[0], h))
    assert np.allclose(dout, numerical_gradient(lambda: sgns.negative_sampling(h, out)[0], out))


def test_log_sigmoid_is_stable() -> None:
    y = sgns.log_sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert np.isfinite(y).all() and abs(y[0] + 1000) < 1e-9 and abs(y[2]) < 1e-12


def test_keep_probability_and_pairs() -> None:
    assert sgns.keep_probability([5, 0], 0.0).tolist() == [1.0, 1.0]
    k = sgns.keep_probability([1, 999], 0.01)
    r = 0.01 / 0.999
    assert k[0] == 1.0 and abs(k[1] - (np.sqrt(r) + r)) < 1e-12
    c, o = sgns.skipgram_pairs([0, 1, 2, 3], 2)
    assert len(c) == 2 * (3 + 2)  # 2 * sum over d of (n - d)
    assert (np.abs(c - o) <= 2).all()


# ---------------------------------------------------------------- count models


def test_cooccurrence_symmetric_and_harmonic() -> None:
    X = tokens.cooccurrence([0, 1, 2], 3, window=2, harmonic=True)
    assert np.allclose(X, X.T) and abs(X[0, 2] - 0.5) < 1e-12 and X[0, 1] == 1.0


def test_ppmi_closed_form_and_zeros() -> None:
    X = np.array([[1.0, 3.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 0.0]])
    M = tokens.ppmi(X, alpha=1.0)
    pmi01 = np.log((3 / 8) / ((4 / 8) * (5 / 8)))
    assert abs(M[0, 1] - pmi01) < 1e-12
    assert M[0, 0] == 0.0  # negative PMI is clipped
    assert (M[2] == 0).all() and (M[:, 2] == 0).all()


def test_ppmi_embeddings_cluster_classes() -> None:
    _same_class(tokens.ppmi_embeddings(TOKS, VOCAB, window=1))


def test_lsa_eckart_young_and_entropy() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(6, 5))
    s = np.linalg.svd(X, compute_uv=False)
    assert abs(np.linalg.norm(X - tokens.rank_k(X, 2)) - np.sqrt((s[2:] ** 2).sum())) < 1e-10
    e = tokens.lsa(X, [str(i) for i in range(6)], 2)
    assert np.allclose(np.linalg.norm(e.vectors, axis=0), s[:2])
    assert (e.vectors[np.abs(e.vectors).argmax(axis=0), [0, 1]] > 0).all()
    assert np.allclose(tokens.log_entropy(np.array([[3.0], [0.0]])), [[np.log(4)], [0.0]])


def test_lsa_on_documents() -> None:
    docs = [TOKS[i : i + 4] for i in range(0, len(TOKS), 4)]
    X = tokens.log_entropy(tokens.term_document(docs, VOCAB))
    e = tokens.lsa(X, VOCAB.words, 2)
    assert e.similarity("cat", "runs") > 0.99 and e.similarity("cat", "owl") < 0.1


# ---------------------------------------------------------------- neural models


def test_cw_loss_gradients() -> None:
    rng = np.random.default_rng(3)
    m = WindowScorer(
        rng.normal(size=(6, 2)), rng.normal(size=(4, 6)), rng.normal(size=4), rng.normal(size=4)
    )
    win, bad = rng.integers(0, 6, (5, 3)), rng.integers(0, 6, (5, 3))
    loss, g = cw_loss(m, win, bad)
    assert abs(loss - np.maximum(1 - m.score(win) + m.score(bad), 0).mean()) < 1e-12
    for name in ("E", "W1", "b1", "w2"):
        p = getattr(m, name)
        num = numerical_gradient(lambda: cw_loss(m, win, bad)[0], p)
        assert np.allclose(getattr(g, name), num, atol=1e-6), name


def test_train_cw() -> None:
    e = tokens.train_cw(TOKS, VOCAB, dim=8, width=3, hidden=8, steps=300, batch=32)
    assert e.losses[-1] < e.losses[0]
    with pytest.raises(ValueError):
        tokens.train_cw(TOKS, VOCAB, width=4)
    with pytest.raises(ValueError):
        tokens.train_cw(["the"], VOCAB, width=3)


def test_word2vec_clusters_and_reproducible() -> None:
    kw = {"dim": 8, "epochs": 5, "batch": 64, "subsample": 0.0}
    e = tokens.train_word2vec(TOKS, VOCAB, **kw)  # type: ignore[arg-type]
    _same_class(e)
    assert e.losses[-1] < e.losses[0]
    again = tokens.train_word2vec(TOKS, VOCAB, **kw)  # type: ignore[arg-type]
    assert np.array_equal(e.vectors, again.vectors)


def test_glove_loss_gradients() -> None:
    rng = np.random.default_rng(4)
    W, C, b, c = (
        rng.normal(size=(4, 3)),
        rng.normal(size=(4, 3)),
        rng.normal(size=4),
        rng.normal(size=4),
    )
    i, j = np.array([0, 1, 1, 3]), np.array([2, 0, 3, 3])
    x = np.array([1.0, 4.0, 2.0, 7.0])
    wt = tokens.glove_weight(x, x_max=5.0)
    _, *grads = tokens.glove_loss(W, C, b, c, i, j, x, wt)
    for p, g in zip((W, C, b, c), grads, strict=True):
        assert np.allclose(
            g, numerical_gradient(lambda: tokens.glove_loss(W, C, b, c, i, j, x, wt)[0], p)
        )


def test_glove_weight_closed_form() -> None:
    assert np.allclose(
        tokens.glove_weight([1.0, 50.0, 200.0], 100.0, 0.5), [0.1, np.sqrt(0.5), 1.0]
    )


def test_train_glove() -> None:
    X = tokens.cooccurrence(VOCAB.encode(TOKS), len(VOCAB), window=1)
    e = tokens.train_glove(X, VOCAB.words, dim=8, epochs=60, lr=0.1, x_max=10.0)
    assert e.losses[-1] < 0.1 * e.losses[0]
    _same_class(e)
    with pytest.raises(ValueError):
        tokens.train_glove(X, VOCAB.words[:-1])


def test_fasttext_subwords() -> None:
    assert char_ngrams("ab", 3, 3) == ["<ab", "ab>"]
    assert char_ngrams("ab", 5, 6) == []
    assert fnv1a("") == 2166136261 and fnv1a("a") == 0xE40C292C
    ft = tokens.train_fasttext(TOKS, VOCAB, dim=8, buckets=50, epochs=3, batch=64, subsample=0.0)
    assert ft.rows.shape == (len(VOCAB) + 50, 8)
    w = "cat"
    ids = [*ft.subword_rows(w), VOCAB.words.index(w)]
    assert np.allclose(ft.vector(w), ft.rows[ids].mean(axis=0))
    # An out-of-vocabulary word still gets a vector from its n-grams.
    assert np.allclose(ft.vector("cats"), ft.rows[ft.subword_rows("cats")].mean(axis=0))
    assert ft.embeddings().words == VOCAB.words and ft.embeddings(["cats"]).dim == 8


def test_fasttext_word_without_rows() -> None:
    ft = FastText(("a",), np.ones((3, 2)), 2, 9, 9, np.zeros(0))
    assert ft.vector("zz").tolist() == [0.0, 0.0]
    assert ft.vector("a").tolist() == [1.0, 1.0]


# ---------------------------------------------------------------- analogy and debias


def test_analogy_parallelogram() -> None:
    rng = np.random.default_rng(5)
    base, g = rng.normal(size=(3, 6)), rng.normal(size=6)
    words = ("man", "woman", "king", "queen", "boy", "girl")
    V = np.array([base[0], base[0] + g, base[1], base[1] + g, base[2], base[2] + g])
    e = Embeddings(words, V)
    assert tokens.analogy(e, "man", "woman", "king", k=1) == ["queen"]
    assert tokens.analogy_rank(e, "man", "woman", "king", "queen") == 1
    assert tokens.analogy_rank(e, "man", "woman", "boy", "girl") == 1


def test_debias_neutralize_equalize() -> None:
    rng = np.random.default_rng(6)
    V = rng.normal(size=(5, 4))
    V[1] = V[0] * np.array([-1, 1, 1, 1])  # he/she differ in axis 0 only
    e = Embeddings(("he", "she", "nurse", "doctor", "zero"), V)
    g = tokens.bias_direction(e, [("he", "she")])
    assert abs(abs(g[0]) - 1) < 1e-10 and e.unit()[0] @ g > 0
    n = tokens.neutralize(e, ["nurse", "doctor"], g)
    assert tokens.direct_bias(n, ["nurse", "doctor"], g) < 1e-12
    q = tokens.equalize(n, [("he", "she")], g)
    assert np.allclose(np.linalg.norm(q.vectors[:2], axis=1), 1.0)
    d = q.vectors[2]
    assert abs(q.vectors[0] @ d - q.vectors[1] @ d) < 1e-12
    with pytest.raises(ValueError):
        tokens.bias_direction(e, [])


def test_debias_degenerate_vectors() -> None:
    g = np.array([1.0, 0.0])
    # A word lying entirely along g neutralizes to zero; equal words have no g-offset.
    e = Embeddings(("a", "b", "c"), np.array([[2.0, 0.0], [0.0, 1.0], [0.0, 1.0]]))
    assert np.allclose(tokens.neutralize(e, ["a"], g).vectors[0], 0.0)
    q = tokens.equalize(e, [("b", "c")], g)
    assert np.allclose(q.vectors[1], q.vectors[2])
    # Orthogonal pair: the sign rule falls back to +1.
    z = Embeddings(("x", "y"), np.array([[0.0, 1.0], [0.0, 1.0]]))
    assert np.isfinite(tokens.bias_direction(z, [("x", "y")])).all()
