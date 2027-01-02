"""Tests of the output layers, factorization, translation, sentence, context and cost modules."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import tokens


def _corpus(n: int = 4000, size: int = 12, seed: int = 0) -> np.ndarray:
    """Token ids of a Markov chain that mostly steps to the next word."""
    rng = np.random.default_rng(seed)
    ids = np.zeros(n, dtype=int)
    for i in range(1, n):
        ids[i] = (ids[i - 1] + 1) % size if rng.random() < 0.7 else rng.integers(size)
    return ids


def _embeddings(vectors: np.ndarray, prefix: str) -> tokens.Embeddings:
    return tokens.Embeddings([f"{prefix}{i}" for i in range(len(vectors))], vectors)


# Output layers


def test_huffman_depths_match_a_hand_built_code() -> None:
    tree = tokens.huffman_tree(np.array([8, 4, 2, 1, 1]))
    np.testing.assert_array_equal(tree.depths, [1, 2, 3, 4, 4])


def test_huffman_mean_path_is_within_one_bit_of_the_entropy() -> None:
    counts = np.random.default_rng(0).integers(1, 500, size=50)
    p = counts / counts.sum()
    mean, entropy = p @ tokens.huffman_tree(counts).depths, -p @ np.log2(p)
    assert entropy <= mean < entropy + 1


def test_tree_probabilities_sum_to_one() -> None:
    tree = tokens.huffman_tree(np.arange(1, 8))
    scores = np.random.default_rng(0).normal(size=(3, 6))
    assert np.allclose(np.exp(tree.log_probs(scores)).sum(axis=-1), 1, rtol=1e-6)


def test_huffman_tree_needs_two_words() -> None:
    with pytest.raises(ValueError, match="at least two"):
        tokens.huffman_tree(np.array([3]))


def test_nce_gradient_matches_finite_differences() -> None:
    rng = np.random.default_rng(0)
    scores, log_noise = rng.normal(size=(4, 6)), np.log(rng.dirichlet(np.ones(6), size=4))
    _, grad = tokens.nce_loss(scores, log_noise, 5)
    numeric = np.zeros_like(scores)
    for i in np.ndindex(*scores.shape):
        step = np.zeros_like(scores)
        step[i] = 1e-6
        up = tokens.nce_loss(scores + step, log_noise, 5)[0]
        numeric[i] = (up - tokens.nce_loss(scores - step, log_noise, 5)[0]) / 2e-6
    assert np.allclose(grad, numeric, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("method", ["softmax", "hierarchical", "nce"])
def test_every_output_layer_learns_the_bigrams(method: str) -> None:
    fit = tokens.train_output_layer(_corpus(), 12, method, steps=400)
    assert fit.cross_entropy[-1] < 0.75 * np.log(12)


def test_unknown_output_layer_is_rejected() -> None:
    with pytest.raises(ValueError, match="method"):
        tokens.train_output_layer(_corpus(200), 12, "sampled")


# Factorization


def test_sgns_optimum_is_the_shifted_pmi() -> None:
    X = np.random.default_rng(0).integers(1, 30, size=(8, 8)).astype(float)
    S = tokens.shifted_pmi(X, negatives=5)
    best = tokens.sgns_objective(S, X, negatives=5)
    rng = np.random.default_rng(1)
    for _ in range(5):
        assert tokens.sgns_objective(S + 0.1 * rng.normal(size=S.shape), X, negatives=5) > best
    W, C = tokens.factorize_sgns(X, 8, negatives=5)
    assert np.allclose(W @ C.T, S, atol=0.05)


def test_negatives_shift_the_pmi_by_a_constant() -> None:
    X = np.arange(1.0, 17).reshape(4, 4)
    gap = tokens.shifted_pmi(X, negatives=1) - tokens.shifted_pmi(X, negatives=7)
    assert np.allclose(gap, np.log(7), rtol=1e-6)


def test_sppmi_embeddings_have_the_requested_shape() -> None:
    words = [f"w{i}" for i in _corpus(1000)]
    vocab = tokens.build_vocab(words)
    assert tokens.sppmi_embeddings(words, vocab, dim=5).dim == 5
    with pytest.raises(ValueError, match="dim"):
        tokens.sppmi_embeddings(words, vocab, dim=len(vocab) + 1)


def test_factorization_rejects_bad_counts() -> None:
    with pytest.raises(ValueError, match="at least one count"):
        tokens.shifted_pmi(np.array([[1.0, 1.0], [0.0, 0.0]]))
    with pytest.raises(ValueError):
        tokens.sgns_objective(np.zeros((2, 3)), np.ones((2, 2)))


# Translation


def test_procrustes_recovers_a_rotation() -> None:
    rng = np.random.default_rng(0)
    X, Q = rng.normal(size=(20, 5)), np.linalg.qr(rng.normal(size=(5, 5)))[0]
    assert np.allclose(tokens.procrustes(X, X @ Q), Q, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("orthogonal", [True, False])
def test_translation_of_a_rotated_space_is_exact(orthogonal: bool) -> None:
    rng = np.random.default_rng(0)
    X, Q = rng.normal(size=(40, 5)), np.linalg.qr(rng.normal(size=(5, 5)))[0]
    source, target = _embeddings(X, "a"), _embeddings(X @ Q, "b")
    pairs = [(f"a{i}", f"b{i}") for i in range(40)]
    W = tokens.fit_translation(source, target, pairs[:15], orthogonal=orthogonal)
    assert np.isclose(tokens.translation_precision(source, target, W, pairs[15:]), 1, rtol=1e-6)
    assert tokens.translate(source, target, W, "a30", k=1)[0][0] == "b30"


def test_csls_penalizes_a_hub() -> None:
    similarity = np.array([[0.80, 0.78, 0.1], [0.80, 0.1, 0.1], [0.80, 0.1, 0.1]])
    assert similarity[0].argmax() == 0
    assert tokens.csls(similarity, k=2)[0].argmax() == 1


def test_translation_rejects_bad_input() -> None:
    E = _embeddings(np.eye(3), "a")
    with pytest.raises(ValueError):
        tokens.procrustes(np.ones((3, 2)), np.ones((4, 2)))
    with pytest.raises(ValueError):
        tokens.fit_translation(E, E, [])
    with pytest.raises(ValueError):
        tokens.translation_precision(E, E, np.eye(3), [])


# Sentences


def test_paragraph_vectors_group_documents_by_topic() -> None:
    rng, topic = np.random.default_rng(0), np.arange(40) % 2
    docs = [10 * k + rng.integers(10, size=30) for k in topic]
    D, losses = tokens.paragraph_vectors(docs, 20, dim=8, epochs=30)
    U = D / np.linalg.norm(D, axis=1, keepdims=True)
    M = U @ U.T
    np.fill_diagonal(M, -np.inf)
    assert (topic[M.argmax(axis=1)] == topic).mean() > 0.9
    assert losses[-1] < losses[0]


def test_mean_pool_returns_unit_averages() -> None:
    V = np.array([[1.0, 0.0], [0.0, 1.0], [3.0, 0.0]])
    pooled = tokens.mean_pool(np.array([[0, 1], [0, 2]]), V)
    assert np.allclose(pooled, [[0.5**0.5, 0.5**0.5], [1, 0]], rtol=1e-6)


def test_siamese_training_fits_the_labels() -> None:
    rng = np.random.default_rng(0)
    S = rng.integers(20, size=(20, 4))
    pairs, labels = np.array([[0, 1], [2, 3], [4, 5]]), np.array([1.0, 0.0, 1.0])
    V, losses = tokens.train_siamese(S, pairs, labels, rng.normal(size=(20, 8)))
    U = tokens.mean_pool(S, V)
    assert np.allclose((U[pairs[:, 0]] * U[pairs[:, 1]]).sum(axis=1), labels, atol=0.1)
    assert losses[-1] < losses[0]
    with pytest.raises(ValueError):
        tokens.train_siamese(S, pairs[:, :1], labels, V)


# Context


def test_bilm_directions_see_only_their_own_side() -> None:
    lm = tokens.BiLM(10, dim=4)
    a = np.array([[1, 2, 3, 4, 5]])
    b = np.array([[1, 2, 3, 4, 9]])
    A, B = lm.layers(a), lm.layers(b)
    assert A.shape == (2, 1, 5, 8)
    assert np.allclose(A[1, 0, 2, :4], B[1, 0, 2, :4], rtol=1e-6)
    assert not np.allclose(A[1, 0, 2, 4:], B[1, 0, 2, 4:], rtol=1e-6)
    assert np.allclose(A[0, 0, 2], B[0, 0, 2], rtol=1e-6)


def test_bilm_training_lowers_the_loss() -> None:
    sentences = _corpus(1000, size=10).reshape(-1, 10)
    lm, losses = tokens.train_bilm(sentences, 10, dim=8, steps=60)
    assert losses[-1] < losses[0]
    assert np.isfinite(float(lm.loss(sentences).data))


def test_scalar_mix_weights_the_layers() -> None:
    layers = np.stack([np.ones((2, 3)), 3 * np.ones((2, 3))])
    assert np.allclose(tokens.scalar_mix(layers, (0, 0), gamma=2.0), 4, rtol=1e-6)
    with pytest.raises(ValueError):
        tokens.scalar_mix(layers, (0, 0, 0))


# Weight tying


def test_tying_saves_one_embedding_table() -> None:
    ids = _corpus(600)
    tied, untied = (
        tokens.train_language_model(ids, ids[:200], 12, t, d_model=8, steps=20, evaluations=2)
        for t in (True, False)
    )
    assert untied.parameters - tied.parameters == 12 * 8
    assert tied.tied and not untied.tied
    assert tied.val_loss[-1] < tied.val_loss[0]


def test_tying_needs_more_text_than_one_context() -> None:
    with pytest.raises(ValueError, match="more than 16 words"):
        tokens.train_language_model(np.arange(5), np.arange(50), 50, True, context=16)


# Cost


def test_premium_of_bytes_is_the_ratio_of_utf8_lengths() -> None:
    texts = {"latin": "abcd", "kana": "にほ"}
    premium = tokens.tokenization_premium(tokens.ByteTokenizer(), texts, "latin")
    assert np.isclose(premium["latin"], 1, rtol=1e-6)
    assert np.isclose(premium["kana"], 1.5, rtol=1e-6)
    with pytest.raises(ValueError):
        tokens.tokenization_premium(tokens.ByteTokenizer(), texts, "greek")


def test_digit_groups_start_from_either_side() -> None:
    assert tokens.group_digits(1234567, direction="left") == ["123", "456", "7"]
    assert tokens.group_digits(1234567, direction="right") == ["1", "234", "567"]
    with pytest.raises(ValueError, match="direction"):
        tokens.group_digits(12, direction="up")


def test_grouping_from_the_right_survives_an_extra_digit() -> None:
    left, right = (tokens.chunk_predictability(2, 1, d) for d in ("left", "right"))
    assert right[1] > left[1] + 0.2
    with pytest.raises(ValueError):
        tokens.chunk_predictability(4)
