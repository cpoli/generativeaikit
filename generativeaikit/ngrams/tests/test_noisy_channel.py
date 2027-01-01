"""The noisy channel: its error rate, its likelihood and exact decoding."""

from itertools import product

import numpy as np
import pytest

from generativeaikit import ngrams as ng

TOKENS = ["<unk>", "cat", "car", "at", "."]


def test_garble_hits_the_error_rate_and_keeps_punctuation():
    sent = ["a" * 20_000, "?!"]
    got = ng.garble(sent, 0.2, seed=0)
    assert got[1] == "?!"
    wrong = np.mean([c != "a" for c in got[0]])
    assert abs(wrong - 0.2) < 0.015  # 5 standard errors
    assert set(got[0]) == set("abcdefghijklmnopqrstuvwxyz")


def test_candidates_are_ranked_by_likelihood():
    ids, ll = ng.spelling_candidates("cbt", TOKENS, 0.1)
    assert ids.tolist() == [1, 2]
    assert np.isclose(ll[0], np.log(0.1 / 25) + 2 * np.log(0.9), rtol=1e-6)
    assert ng.spelling_candidates("cbt", TOKENS, 0.1, max_candidates=1)[0].tolist() == [1]


def test_word_of_unknown_length_falls_back_to_id_zero():
    ids, ll = ng.spelling_candidates("abcdefgh", TOKENS, 0.1)
    assert ids.tolist() == [0]
    assert ll.tolist() == [0.0]


@pytest.mark.parametrize("order", [1, 2])
def test_decoder_matches_exhaustive_search(order):
    rng = np.random.default_rng(3)
    model = ng.witten_bell(rng.integers(0, 6, 60), 6, order)
    cands = [(rng.permutation(6)[:3], rng.normal(size=3)) for _ in range(5)]

    def score(choice):
        path = np.array([0] + [c[0][j] for c, j in zip(cands, choice, strict=True)])
        prior = np.log(model.prob(path[:-1, None], path[1:])).sum()
        return 0.7 * prior + sum(c[1][j] for c, j in zip(cands, choice, strict=True))

    best = max(product(range(3), repeat=5), key=score)
    expected = [int(c[0][j]) for c, j in zip(cands, best, strict=True)]
    assert ng.noisy_channel_decode(cands, model, lm_weight=0.7).tolist() == expected


def test_rejects_bad_arguments():
    with pytest.raises(ValueError, match="error_rate"):
        ng.spelling_candidates("at", TOKENS, 0.0)
    ids = np.array([0, 1, 2, 0, 1])
    with pytest.raises(ValueError, match="bigram"):
        ng.noisy_channel_decode([], ng.witten_bell(ids, 3, 3))
    with pytest.raises(ValueError, match="lm_weight"):
        ng.noisy_channel_decode([], ng.witten_bell(ids, 3, 2), lm_weight=-1.0)
