"""Language models used as decoding test beds."""

import itertools
import math

import numpy as np
import pytest

from generativeaikit import neural
from generativeaikit.decoding import (
    GPTLM,
    MarkovLM,
    NGramLM,
    TopicLM,
    enumerate_sequences,
    random_markov_lm,
    random_topic_lm,
    sequence_log_prob,
)
from generativeaikit.decoding.utils import softmax


def test_markov_lm_uses_initial_then_transition():
    lm = MarkovLM(np.array([0.25, 0.75]), np.array([[1.0, 0.0], [0.5, 0.5]]))
    assert lm.vocab_size == 2
    assert np.allclose(np.exp(lm.logits(np.array([], dtype=np.int64))), [0.25, 0.75])
    assert lm.logits(np.array([1, 0])).tolist() == [0.0, -np.inf]


def test_random_markov_lm_validates_and_normalises():
    lm = random_markov_lm(5, seed=3, concentration=0.5)
    assert np.allclose(lm.initial.sum(), 1) and np.allclose(lm.transition.sum(1), 1)
    with pytest.raises(ValueError):
        random_markov_lm(1)
    with pytest.raises(ValueError):
        random_markov_lm(3, concentration=0.0)


def test_sequence_log_prob_is_the_chain_rule_product():
    lm = random_markov_lm(3, seed=2)
    direct = math.log(lm.transition[0, 2] * lm.transition[2, 1])
    assert abs(sequence_log_prob(lm, np.array([0]), np.array([2, 1])) - direct) < 1e-10
    with pytest.raises(TypeError):
        sequence_log_prob(lm, np.array([0.5]), np.array([1]))


def test_enumerate_sequences_is_a_distribution_in_lexicographic_order():
    lm = random_markov_lm(3, seed=0)
    seqs, probs = enumerate_sequences(lm, np.array([1]), 3)
    assert seqs.shape == (27, 3) and seqs[5].tolist() == [0, 1, 2]
    assert abs(probs.sum() - 1) < 1e-10
    with pytest.raises(ValueError):
        enumerate_sequences(lm, np.array([1]), 0)


def test_ngram_lm_matches_hand_counts():
    ids = np.array([0, 1, 0, 1, 0])
    lm = NGramLM.fit(ids, 2, order=2, beta=1.0)
    assert lm.vocab_size == 2
    unigram = np.array([4, 3]) / 7  # add-one counts (3 + 1, 2 + 1) / (5 + 2)
    assert np.allclose(np.exp(lm.logits(np.array([], dtype=np.int64))), unigram)
    # after a 0: N(0, 1) = 2, N(0) = 2, so p = (count + p_1) / (2 + 1)
    assert np.allclose(np.exp(lm.logits(np.array([1, 0]))), (np.array([0, 2]) + unigram) / 3)
    # an unseen context falls back to the lower order exactly
    lm3 = NGramLM.fit(np.array([0, 0, 0]), 3, order=2)
    assert np.allclose(lm3.logits(np.array([2])), lm3.logits(np.array([], dtype=np.int64)))


def test_ngram_lm_distribution_sums_to_one_and_short_ids():
    rng = np.random.default_rng(0)
    lm = NGramLM.fit(rng.integers(0, 5, 300), 5, order=4, beta=2.0)
    for prefix in ([], [1], [1, 2], [4, 3, 2, 1, 0]):
        assert abs(np.exp(lm.logits(np.array(prefix, dtype=np.int64))).sum() - 1) < 1e-10
    short = NGramLM.fit(np.array([1]), 3, order=3)
    assert len(short.codes[2]) == 0
    with pytest.raises(ValueError):
        NGramLM.fit(np.array([0]), 2**40, order=2)


def test_gpt_lm_matches_the_model_and_windows_the_prefix():
    model = neural.TinyGPT(6, 8, 1, 2, 4, seed=0)
    lm = GPTLM(model)
    assert lm.vocab_size == 6
    ids = np.array([1, 2, 3, 4, 5, 0])
    with neural.no_grad():
        want = model(ids[None, -4:]).data[0, -1]
    assert np.allclose(lm.logits(ids), want)
    with pytest.raises(ValueError):
        lm.logits(np.array([], dtype=np.int64))


def test_topic_lm_marginal_equals_the_brute_force_mixture():
    lm = random_topic_lm(3, 4, seed=1)
    assert (lm.n_topics, lm.n_words, lm.vocab_size) == (3, 4, 7)
    for words in itertools.product(range(4), repeat=3):
        w = np.array(words)
        per_topic = (
            lm.initial[:, w[0]] * lm.transition[:, w[0], w[1]] * lm.transition[:, w[1], w[2]]
        )
        want = math.log(lm.prior @ per_topic)
        assert abs(sequence_log_prob(lm, np.array([], dtype=np.int64), w) - want) < 1e-10


def test_topic_lm_marker_conditions_on_its_topic():
    lm = random_topic_lm(2, 3, seed=0)
    logits = lm.logits(np.array([4, 2]))  # marker of topic 1, then word 2
    assert np.allclose(softmax(logits)[:3], lm.transition[1, 2])
    assert np.all(np.isinf(logits[3:]))
    assert np.allclose(softmax(lm.logits(np.array([3])))[:3], lm.initial[0])
    assert np.allclose(lm.posterior(np.array([], dtype=np.int64)), lm.prior)
    with pytest.raises(ValueError):
        lm.posterior(np.array([0, 3]))
    with pytest.raises(ValueError):
        lm.logits(np.array([3, 4]))


def test_topic_lm_posterior_is_bayes_rule():
    lm = TopicLM(
        np.array([0.5, 0.5]),
        np.array([[0.9, 0.1], [0.1, 0.9]]),
        np.array([[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]]),
    )
    assert np.allclose(lm.posterior(np.array([0])), [0.9, 0.1])
    assert np.allclose(lm.posterior(np.array([0, 1])), [0.9, 0.1])


def test_random_topic_lm_validates():
    with pytest.raises(ValueError):
        random_topic_lm(0, 3)
    with pytest.raises(ValueError):
        random_topic_lm(2, 1)
    with pytest.raises(ValueError):
        random_topic_lm(2, 3, concentration=-1.0)
