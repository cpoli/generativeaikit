"""Tests of the breakthroughs added to the history: temperature, minimum Bayes risk,
forward-backward, the repetition penalty, attribute control, distortion-free watermarks,
lookahead decoding and EAGLE."""

import itertools

import numpy as np
import pytest

from generativeaikit import decoding as dec
from generativeaikit import neural
from generativeaikit.decoding.utils import log_softmax, softmax, train_char_gpt

LOG0 = -np.inf


# --- temperature


def test_entropy_limits_and_impossible_tokens():
    np.testing.assert_allclose(dec.entropy(np.array([0.0, 0.0, LOG0])), np.log(2), rtol=1e-6)
    assert np.isclose(dec.entropy(np.array([0.0, LOG0])), 0.0, atol=1e-12)


@pytest.mark.parametrize("target", [0.01, 0.7, 1.5])
def test_temperature_for_entropy_inverts_entropy(target):
    logits = np.array([3.0, 1.0, 0.5, -2.0, -4.0, LOG0])
    t = dec.temperature_for_entropy(logits, target)
    np.testing.assert_allclose(dec.entropy(logits / t), target, rtol=1e-6)


@pytest.mark.parametrize("target", [0.0, np.log(2), np.log(3), 2.0])
def test_temperature_for_entropy_rejects_unreachable_targets(target):
    with pytest.raises(ValueError, match="strictly between"):
        dec.temperature_for_entropy(np.array([1.0, 1.0, 0.0]), target)


# --- minimum Bayes risk


def test_ngram_f1_by_hand():
    a, b = np.array([1, 2, 3, 3]), np.array([3, 1, 4, 4])
    np.testing.assert_allclose(dec.ngram_f1(a, b), 0.5, rtol=1e-6)
    np.testing.assert_allclose(dec.ngram_f1(a, a, n=2), 1.0, rtol=1e-6)
    assert np.isclose(dec.ngram_f1(a[:1], b[:1], n=2), 0.0, atol=1e-12)


def test_mbr_with_exact_match_is_map_and_with_f1_is_optimal():
    lm = dec.random_markov_lm(4, seed=3, concentration=0.5)
    seqs, probs = dec.enumerate_sequences(lm, np.array([0]), 3)
    pool = list(seqs)
    exact = dec.mbr_decode(pool, lambda h, r: float(np.array_equal(h, r)), weights=probs)
    assert exact.index == np.argmax(probs)
    np.testing.assert_allclose(exact.expected_utility, probs / probs.sum(), rtol=1e-6)
    f1 = dec.mbr_decode(pool, weights=probs)
    assert f1.expected_utility[f1.index] >= f1.expected_utility[exact.index]
    chosen = dec.mbr_decode(pool, weights=probs, candidates=[pool[5]])
    np.testing.assert_allclose(chosen.expected_utility[0], f1.expected_utility[5], rtol=1e-6)


def test_mbr_validation():
    x = [np.array([1])]
    with pytest.raises(ValueError, match="at least one"):
        dec.mbr_decode([])
    for w in ([1.0, 1.0], [-1.0], [0.0]):
        with pytest.raises(ValueError, match="weights"):
            dec.mbr_decode(x, weights=np.array(w))


# --- forward-backward


def test_forward_backward_matches_enumeration():
    hmm = dec.casino_hmm()
    obs = np.array([5, 5, 0, 3, 5])
    paths = np.array(list(itertools.product(range(2), repeat=len(obs))))
    p = np.exp([dec.path_log_prob(hmm, path, obs) for path in paths])
    post = dec.forward_backward(hmm, obs)
    np.testing.assert_allclose(post.log_likelihood, np.log(p.sum()), rtol=1e-6)
    np.testing.assert_allclose(post.probs[:, 1], p @ paths / p.sum(), rtol=1e-6)
    np.testing.assert_array_equal(post.states, (p @ paths / p.sum() > 0.5).astype(int))


def test_forward_backward_is_stable_on_long_sequences_and_rejects_impossible_ones():
    hmm = dec.casino_hmm()
    post = dec.forward_backward(hmm, dec.sample_hmm(hmm, 5000, 0).observations)
    assert np.isfinite(post.log_likelihood)
    np.testing.assert_allclose(post.probs.sum(axis=1), 1.0, rtol=1e-6)
    sure = dec.HMM(np.array([1.0, 0.0]), np.eye(2), np.eye(2))
    with pytest.raises(ValueError, match="impossible"):
        dec.forward_backward(sure, np.array([0, 1]))


# --- repetition penalty


def test_repetition_penalty_signs_and_window():
    logits = np.array([2.0, -1.0, 0.5])
    prompt, generated = np.array([0]), np.array([1, 1])
    out = dec.repetition_penalty_processor(2.0)(prompt, generated, logits)
    np.testing.assert_allclose(out, [1.0, -2.0, 0.5], rtol=1e-6)
    out = dec.repetition_penalty_processor(2.0, window=2)(prompt, generated, logits)
    np.testing.assert_allclose(out, [2.0, -2.0, 0.5], rtol=1e-6)
    np.testing.assert_allclose(logits, [2.0, -1.0, 0.5], rtol=1e-6)


def test_repetition_penalty_rejects_rewards():
    with pytest.raises(ValueError, match="at least 1"):
        dec.repetition_penalty(np.zeros(2), np.array([0]), 0.5)
    with pytest.raises(ValueError, match="at least 1"):
        dec.repetition_penalty_processor(0.5)


# --- attribute control


def _topics():
    lm = dec.random_topic_lm(2, 5, seed=1, concentration=0.5)
    return lm, [np.array([5]), np.array([6])]


def test_control_at_strength_one_is_the_conditional_model():
    lm, codes = _topics()
    prefix = np.array([2, 0])
    expected = softmax(lm.logits(np.concatenate([codes[1], prefix])))[:5]
    gedi = dec.gedi_discriminator(lm, codes, 1)
    fudge = dec.fudge_discriminator(
        lambda x: float(lm.posterior(x)[1]) if np.all(x < 5) else 0.0, lm.vocab_size
    )
    for disc in (gedi, fudge):
        out = dec.control_processor(disc)(prefix[:1], prefix[1:], lm.logits(prefix))
        np.testing.assert_allclose(softmax(out)[:5], expected, rtol=1e-6)


def test_control_strength_zero_and_prior():
    lm, codes = _topics()
    prefix = np.array([2])
    logits = lm.logits(prefix)
    dead = np.full(lm.vocab_size, LOG0)
    np.testing.assert_allclose(dec.attribute_logits(logits, dead, 0.0), log_softmax(logits))
    even = dec.gedi_discriminator(lm, codes, 0)(prefix)[:5]
    likely = dec.gedi_discriminator(lm, codes, 0, prior=np.array([3.0, 1.0]))(prefix)[:5]
    odds = np.exp(even) / (1 - np.exp(even))
    np.testing.assert_allclose(np.exp(likely), 3 * odds / (1 + 3 * odds), rtol=1e-6)


def test_control_validation():
    lm, codes = _topics()
    with pytest.raises(ValueError, match="strength"):
        dec.control_processor(lambda x: x, -1.0)
    with pytest.raises(ValueError, match="two classes"):
        dec.gedi_discriminator(lm, codes[:1], 0)
    with pytest.raises(ValueError, match="index codes"):
        dec.gedi_discriminator(lm, codes, 2)
    with pytest.raises(ValueError, match="prior"):
        dec.gedi_discriminator(lm, codes, 0, prior=np.array([1.0, 0.0]))


# --- distortion-free watermarks


def test_tournament_probs_is_the_knockout_law_and_is_unbiased():
    p = np.array([0.5, 0.3, 0.2])
    g = np.array([1, 0, 1])
    exact = np.zeros(3)
    for x, y in itertools.product(range(3), repeat=2):
        for winner in (x, y):
            if g[winner] == g[x + y - winner] or g[winner] == 1:
                exact[winner] += p[x] * p[y] * (0.5 if g[x] == g[y] else 1.0)
    np.testing.assert_allclose(dec.tournament_probs(p, g[None]), exact, rtol=1e-6)
    every = [
        dec.tournament_probs(p, np.array(b).reshape(2, 3))
        for b in itertools.product((0, 1), repeat=6)
    ]
    np.testing.assert_allclose(np.mean(every, axis=0), p, rtol=1e-6)


def test_gumbel_watermark_keeps_the_token_distribution_over_keys():
    logits = np.log([0.5, 0.3, 0.15, 0.05])
    picks = [
        int(np.argmax(dec.gumbel_watermark_processor(4, key)(np.array([1]), np.array([2]), logits)))
        for key in range(4000)
    ]
    assert dec.chi_square_test(np.array(picks), np.exp(logits)).p_value > 0.01


@pytest.mark.parametrize(
    ("processor", "detect"),
    [
        (dec.gumbel_watermark_processor, dec.detect_gumbel_watermark),
        (dec.tournament_processor, dec.detect_tournament_watermark),
    ],
)
def test_distortion_free_watermarks_are_detected_only_with_the_key(processor, detect):
    lm = dec.random_markov_lm(30, seed=0, concentration=1.0)
    text = dec.generate(lm, np.array([0]), 150, 1, processors=[processor(30, 7)]).tokens
    assert detect(text, 30, 7).p_value < 1e-6
    assert detect(text, 30, 8).p_value > 0.001
    assert detect(np.tile(text, 2), 30, 7).scored < 2 * len(text) - 4
    with pytest.raises(ValueError, match="more tokens"):
        detect(text[:4], 30, 7)


# --- lookahead and EAGLE


@pytest.mark.parametrize(
    ("window", "ngram", "candidates"), [(1, 2, 1), (5, 3, 4), (8, 4, 0), (3, 5, 8)]
)
def test_lookahead_is_greedy(window, ngram, candidates):
    for seed in range(3):
        lm = dec.random_markov_lm(6, seed=seed, concentration=0.3)
        res = dec.lookahead_decode(lm, np.array([1]), 25, window, ngram, candidates)
        greedy = dec.generate(lm, np.array([1]), 25, temperature=0).tokens
        np.testing.assert_array_equal(res.tokens, greedy)
        assert res.accepted.min() >= 1


def test_lookahead_rejects_an_empty_prompt():
    with pytest.raises(ValueError, match="empty"):
        dec.lookahead_decode(dec.random_markov_lm(3, seed=0), np.array([], dtype=int), 2)


@pytest.fixture(scope="module")
def tiny():
    ids = np.tile(np.array([0, 1, 2, 3, 1, 4]), 60)
    model = train_char_gpt(ids, 5, 60, d_model=16, n_layers=1, context=24)
    return model, ids


def test_eagle_learns_and_stays_greedy(tiny):
    model, ids = tiny
    head = dec.EagleHead(model, hidden=16)
    before = model.tok.weight.data.copy()
    losses = dec.train_eagle(model, head, ids, 60).losses
    assert losses[-1] < losses[0]
    np.testing.assert_array_equal(model.tok.weight.data, before)
    for h in (head, dec.EagleHead(model, hidden=16, use_token=False)):
        res = dec.eagle_decode(model, h, ids[:4], 14)
        lm = dec.GPTLM(model)
        greedy = dec.generate(lm, ids[:4], 14, temperature=0).tokens
        np.testing.assert_array_equal(res.tokens, greedy)
        assert res.accepted.min() >= 1 and res.accepted.max() <= 4


def test_eagle_ignores_the_token_in_the_ablation(tiny):
    model, _ = tiny
    f = neural.Tensor(np.random.default_rng(0).normal(size=(1, 16)))
    for use_token in (True, False):
        head = dec.EagleHead(model, hidden=8, use_token=use_token)
        head.outer.weight.data[:] = 1.0
        a, b = (head(f, np.array([t])).data for t in (0, 1))
        assert np.allclose(a, b, rtol=1e-6) is not use_token


def test_eagle_validation(tiny):
    model, ids = tiny
    head = dec.EagleHead(model, hidden=8)
    with pytest.raises(ValueError, match="training window"):
        dec.train_eagle(model, head, ids[:24], 1)
    with pytest.raises(ValueError, match="context"):
        dec.eagle_decode(model, head, ids[:10], 14)
