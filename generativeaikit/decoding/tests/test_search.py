"""Viterbi, beam search, GNMT penalties and diverse beam search."""

import itertools

import numpy as np
import pytest

from generativeaikit import neural
from generativeaikit.decoding import (
    GPTLM,
    HMM,
    beam_search,
    casino_hmm,
    coverage_penalty,
    diverse_beam_search,
    enumerate_sequences,
    generate,
    gnmt_score,
    hmm_scorer,
    length_penalty,
    lm_scorer,
    path_log_prob,
    random_markov_lm,
    sample_hmm,
    sequence_log_prob,
    viterbi,
)


def _table_scorer(table):
    """A scorer from a dict ``prefix tuple -> log probs``; unknown prefixes are uniform."""

    def score(prefix):
        return np.asarray(table.get(tuple(prefix.tolist()), np.log([0.5, 0.5])), dtype=float)

    return score


def test_casino_hmm_and_sampling():
    hmm = casino_hmm()
    assert hmm.n_states == 2
    s = sample_hmm(hmm, 400, seed=0)
    assert s.states.shape == s.observations.shape == (400,)
    # the loaded die rolls more sixes
    assert np.mean(s.observations[s.states == 1] == 5) > np.mean(s.observations[s.states == 0] == 5)


def test_path_log_prob_by_hand():
    hmm = casino_hmm()
    lp = path_log_prob(hmm, np.array([0, 1]), np.array([5, 5]))
    assert abs(lp - np.log(0.5 * (1 / 6) * 0.05 * 0.5)) < 1e-12


def test_viterbi_equals_brute_force():
    hmm = casino_hmm()
    obs = sample_hmm(hmm, 8, seed=3).observations
    best = max(
        (path_log_prob(hmm, np.array(p), obs), p) for p in itertools.product(range(2), repeat=8)
    )
    v = viterbi(hmm, obs)
    assert v.states.tolist() == list(best[1])
    assert abs(v.log_prob - best[0]) < 1e-10


@pytest.mark.parametrize("obs", [np.array([], dtype=int), np.array([-1]), np.array([6])])
def test_bad_observations(obs):
    with pytest.raises(ValueError, match="symbol ids"):
        viterbi(casino_hmm(), obs)


def test_wide_beam_on_the_hmm_is_viterbi():
    hmm = casino_hmm()
    obs = sample_hmm(hmm, 30, seed=1).observations
    res = beam_search(hmm_scorer(hmm, obs), 4, len(obs))
    v = viterbi(hmm, obs)
    assert res.best.tolist() == v.states.tolist()
    assert abs(res.log_probs[0] - v.log_prob) < 1e-10


def test_hmm_scorer_with_impossible_states():
    hmm = HMM(np.array([1.0, 0.0]), np.array([[0.5, 0.5], [0.0, 1.0]]), np.full((2, 2), 0.5))
    res = beam_search(hmm_scorer(hmm, np.array([0, 1, 0])), 4, 3)
    assert all(s[0] == 0 for s in res.sequences)  # state 1 can never start
    assert len(res.sequences) == 3  # 0-0-0, 0-0-1, 0-1-1


def test_width_one_is_greedy():
    lm = random_markov_lm(5, seed=2)
    res = beam_search(lm_scorer(lm, np.array([3])), 1, 6)
    assert res.best.tolist() == generate(lm, np.array([3]), 6, temperature=0).tokens.tolist()


def test_exhaustive_width_is_brute_force():
    lm = random_markov_lm(3, seed=5)
    seqs, probs = enumerate_sequences(lm, np.array([0]), 3)
    res = beam_search(lm_scorer(lm, np.array([0])), 27, 3)
    order = np.argsort(-probs, kind="stable")
    assert np.allclose(np.exp(res.log_probs), probs[order])
    assert res.best.tolist() == seqs[order[0]].tolist()
    assert res.groups.tolist() == [0] * 27


def test_n_best_and_eos_stop():
    lm = random_markov_lm(4, seed=1)
    res = beam_search(lm_scorer(lm, np.array([0])), 3, 10, eos=2, n_best=2)
    assert len(res.sequences) == 2
    for s, lp in zip(res.sequences, res.log_probs, strict=True):
        assert abs(sequence_log_prob(lm, np.array([0]), s) - lp) < 1e-10
        assert 2 not in s[:-1].tolist()


def test_eos_beyond_the_width_is_dropped():
    # step 2 ranks: (0, eos) .33, (0, 0) .27, (1, eos) .20, (1, 0) .10; with width 2 the
    # third-ranked eos is dropped while the live beam is still filled
    log, inf = np.log, -np.inf
    table = {
        (): np.array([log(0.6), log(0.4), inf]),
        (0,): np.array([log(0.45), inf, log(0.55)]),
        (1,): log([0.25, 0.25, 0.5]),
    }
    res = beam_search(_table_scorer(table), 2, 2, eos=2)
    assert [s.tolist() for s in res.sequences] == [[0, 2], [0, 0]]
    assert np.allclose(np.exp(res.log_probs), [0.33, 0.27])


def test_search_ends_when_no_live_beam_remains():
    table = {(): np.array([0.0, -np.inf])}  # only eos is possible
    res = beam_search(_table_scorer(table), 2, 5, eos=0)
    assert [s.tolist() for s in res.sequences] == [[0]]


def test_no_finite_continuation_raises():
    with pytest.raises(ValueError, match="no finite"):
        beam_search(lambda p: np.full(2, -np.inf), 2, 3)


def test_length_penalty_and_scores():
    assert np.allclose(length_penalty(np.array([1, 7]), 1.0), [1.0, 2.0])
    assert float(length_penalty(10, 0.0)) == 1.0
    with pytest.raises(ValueError, match="alpha"):
        length_penalty(3, -0.1)
    with pytest.raises(ValueError, match="length_penalty"):
        beam_search(lambda p: np.zeros(2), 1, 1, length_penalty=-1.0)


def test_coverage_penalty_and_gnmt_score():
    att = np.array([[0.5, 0.25], [0.25, 0.25]])  # coverage 0.75 and 0.5
    want = 0.3 * (np.log(0.75) + np.log(0.5))
    assert abs(coverage_penalty(att, 0.3) - want) < 1e-12
    assert coverage_penalty(np.array([[0.0, 1.0]]), 1.0) == -np.inf
    s = gnmt_score(-6.0, 7, np.eye(2), alpha=1.0, beta=0.2)
    assert abs(s - (-3.0)) < 1e-12


def test_length_penalty_on_tinygpt_favours_longer_hypotheses():
    model = neural.TinyGPT(vocab=5, d_model=16, n_layers=1, n_heads=2, context=16, seed=0)
    assert model.num_parameters() < 25_000
    lm = GPTLM(model)
    score = lm_scorer(lm, np.array([1]))
    plain = beam_search(score, 4, 8, eos=0, length_penalty=0.0)
    long = beam_search(score, 4, 8, eos=0, length_penalty=2.0)
    assert np.mean(long.lengths) >= np.mean(plain.lengths)
    assert np.allclose(long.scores, long.log_probs / length_penalty(long.lengths, 2.0))
    assert np.all(np.diff(long.scores) <= 1e-12)
    for s, lp in zip(long.sequences, long.log_probs, strict=True):
        assert abs(sequence_log_prob(lm, np.array([1]), s) - lp) < 1e-10


def test_diverse_beam_search_without_diversity_repeats_groups():
    lm = random_markov_lm(4, seed=3)
    res = diverse_beam_search(lm_scorer(lm, np.array([0])), 3, 2, 4, diversity=0.0)
    by_group = [
        sorted(tuple(s.tolist()) for s, g in zip(res.sequences, res.groups, strict=True) if g == k)
        for k in range(3)
    ]
    assert by_group[0] == by_group[1] == by_group[2]


def test_diversity_separates_groups():
    lm = random_markov_lm(6, seed=7)
    res = diverse_beam_search(lm_scorer(lm, np.array([0])), 2, 1, 1, diversity=100.0)
    firsts = {int(s[0]) for s in res.sequences}
    assert len(firsts) == 2
    with pytest.raises(ValueError, match="diversity"):
        diverse_beam_search(lm_scorer(lm, np.array([0])), 2, 1, 1, diversity=-1.0)


def test_diverse_groups_finish_independently():
    log = np.log
    # group 0 finishes at step 1; group 1 avoids its tokens and finishes at step 2
    table = {(): log([0.5, 0.3, 0.2]), (2,): log([0.8, 0.1, 0.1])}
    res = diverse_beam_search(_table_scorer(table), 2, 1, 5, diversity=10.0, eos=0)
    got = {(int(g), tuple(s.tolist())) for s, g in zip(res.sequences, res.groups, strict=True)}
    assert got == {(0, (0,)), (0, (1,)), (1, (2, 0)), (1, (2, 1))}
