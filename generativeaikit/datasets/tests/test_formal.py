import math
from collections import Counter

import numpy as np
import pytest

from generativeaikit.datasets import PCFG, DyckData, SequenceTask, dyck, sequence_task, toy_pcfg


def _is_balanced(seq, k):
    stack = []
    for t in seq:
        kind, closing = divmod(int(t), 2)
        assert 0 <= kind < k
        if not closing:
            stack.append(kind)
        elif not stack or stack.pop() != kind:
            return False
    return not stack


def _catalan(m):
    return math.comb(2 * m, m) // (m + 1)


# --- Dyck ------------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 2, 4])
def test_dyck_words_are_balanced_with_correct_depths(k):
    d = dyck(200, k=k, length=16, seed=0)
    assert isinstance(d, DyckData)
    assert d.tokens.shape == d.depth.shape == (200, 16)
    assert len(d.vocab) == 2 * k
    for seq, depth in zip(d.tokens, d.depth, strict=True):
        assert _is_balanced(seq, k)
        steps = np.where(seq % 2 == 0, 1, -1)
        assert np.array_equal(depth, np.cumsum(steps))
    assert set(np.unique(d.tokens // 2).tolist()) == set(range(k))


def test_dyck_samples_shapes_uniformly():
    # Dyck-1 words of length 6: Catalan(3) = 5 shapes, each with probability 1/5.
    d = dyck(5000, k=1, length=6, seed=1)
    counts = Counter(tuple(row) for row in d.tokens.tolist())
    assert len(counts) == _catalan(3)
    freqs = np.array(list(counts.values())) / 5000
    assert np.abs(freqs - 0.2).max() < 0.03


def test_dyck_is_seeded():
    assert np.array_equal(dyck(10, 2, 8, seed=3).tokens, dyck(10, 2, 8, seed=3).tokens)
    assert not np.array_equal(dyck(10, 2, 8, seed=3).tokens, dyck(10, 2, 8, seed=4).tokens)


@pytest.mark.parametrize(("k", "length"), [(0, 4), (5, 4), (1, 3), (1, 0)])
def test_dyck_rejects_bad_arguments(k, length):
    with pytest.raises(ValueError):
        dyck(4, k=k, length=length, seed=0)


# --- PCFG ------------------------------------------------------------------------------


def test_toy_pcfg_rule_probabilities_sum_to_one():
    g = toy_pcfg()
    assert isinstance(g, PCFG)
    for lhs, rules in g.rules.items():
        assert abs(sum(p for _, p in rules) - 1) < 1e-12, lhs


def test_pcfg_sample_log_probs_match_inside_algorithm_and_frequencies():
    g = toy_pcfg()
    s = g.sample(3000, seed=0)
    assert s.tokens.shape[0] == 3000
    assert len(s.sentences) == 3000
    for sent, toks, n in zip(s.sentences[:50], s.tokens[:50], s.lengths[:50], strict=True):
        assert [s.vocab[t] for t in toks[:n]] == list(sent)
        assert (toks[n:] == 0).all()
        assert s.vocab[0] == "<pad>"
    # the exact sentence probability bounds the probability of the sampled derivation
    assert (s.log_probs >= s.derivation_log_probs - 1e-12).all()
    # and matches the empirical frequency of the commonest sentences
    counts = Counter(s.sentences)
    for sent, c in counts.most_common(3):
        p = math.exp(g.log_prob(sent))
        assert abs(c / 3000 - p) < 4 * math.sqrt(p * (1 - p) / 3000) + 1e-3


def test_pcfg_log_prob_sums_over_ambiguous_parses():
    g = toy_pcfg()
    sent = ["the", "cat", "saw", "the", "dog", "with", "a", "telescope"]
    r = g.rules
    p = dict(r["Det"])
    word = {lhs: dict((rhs[0], q) for rhs, q in rules if len(rhs) == 1) for lhs, rules in r.items()}
    binary = {lhs: dict((rhs, q) for rhs, q in rules if len(rhs) == 2) for lhs, rules in r.items()}
    np_ = lambda d, n: word["Det"][d] * word["N"][n] * binary["NP"][("Det", "N")]  # noqa: E731
    pp = binary["PP"][("P", "NP")] * word["P"]["with"] * np_("a", "telescope")
    obj = np_("the", "dog")
    vp_low = binary["VP"][("V", "NP")] * word["V"]["saw"] * binary["NP"][("NP", "PP")] * obj * pp
    vp_high = binary["VP"][("VP", "PP")] * binary["VP"][("V", "NP")] * word["V"]["saw"] * obj * pp
    expected = binary["S"][("NP", "VP")] * np_("the", "cat") * (vp_low + vp_high)
    assert p  # Det has rules
    assert abs(g.log_prob(sent) - math.log(expected)) < 1e-10


def test_pcfg_log_prob_of_ungrammatical_sentence_is_minus_infinity():
    g = toy_pcfg()
    assert g.log_prob(["the", "the"]) == -math.inf
    assert g.log_prob(["the", "dragon"]) == -math.inf
    assert g.log_prob([]) == -math.inf


def test_pcfg_rejects_non_cnf_or_unnormalised_rules():
    with pytest.raises(ValueError, match="sum to 1"):
        PCFG("S", {"S": ((("a",), 0.5),)})
    with pytest.raises(ValueError, match="one terminal or two"):
        PCFG("S", {"S": ((("a", "b", "c"), 1.0),)})
    with pytest.raises(ValueError, match="start"):
        PCFG("X", {"S": ((("a",), 1.0),)})


def test_pcfg_sampling_is_seeded():
    g = toy_pcfg()
    assert g.sample(20, seed=5).sentences == g.sample(20, seed=5).sentences
    assert g.sample(20, seed=5).sentences != g.sample(20, seed=6).sentences


# --- copy, reverse, sort ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "fn"),
    [("copy", lambda x: x), ("reverse", lambda x: x[::-1]), ("sort", np.sort)],
)
def test_sequence_tasks(kind, fn):
    t = sequence_task(kind, n=64, length=7, vocab_size=10, seed=0)
    assert isinstance(t, SequenceTask)
    assert t.tokens.shape == t.mask.shape == (64, 15)
    sep = t.vocab.index("|")
    assert sep == 10 and len(t.vocab) == 11
    assert (t.tokens[:, 7] == sep).all()
    for row, m in zip(t.tokens, t.mask, strict=True):
        assert np.array_equal(row[8:], fn(row[:7]))
        assert m.tolist() == [False] * 8 + [True] * 7
    assert t.tokens[:, :7].max() < 10


def test_sequence_task_rejects_unknown_kind():
    with pytest.raises(ValueError, match="kind"):
        sequence_task("shuffle", 4, 3, 5, seed=0)  # type: ignore[arg-type]
