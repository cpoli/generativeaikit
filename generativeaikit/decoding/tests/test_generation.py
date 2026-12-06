"""The generation loop, processors and degeneration metrics."""

import numpy as np
import pytest

from generativeaikit.decoding import (
    MarkovLM,
    chi_square_test,
    distinct_n,
    generate,
    random_markov_lm,
    repetition_rate,
)


def test_greedy_follows_the_argmax_chain():
    lm = random_markov_lm(6, seed=4)
    g = generate(lm, np.array([2]), 8, temperature=0)
    prev = 2
    for t in g.tokens:
        assert t == int(np.argmax(lm.transition[prev]))
        prev = t
    want = sum(
        np.log(lm.transition[a, b]) for a, b in zip([2, *g.tokens[:-1]], g.tokens, strict=True)
    )
    assert abs(g.log_prob - want) < 1e-10


def test_first_token_distribution_is_the_models():
    lm = random_markov_lm(4, seed=0)
    rng = np.random.default_rng(0)
    first = np.array([generate(lm, np.array([1]), 1, rng).tokens[0] for _ in range(3000)])
    assert chi_square_test(first, lm.transition[1]).p_value > 1e-3


def test_eos_stops_and_zero_steps():
    lm = MarkovLM(np.array([0.5, 0.5]), np.array([[0.0, 1.0], [0.0, 1.0]]))
    g = generate(lm, np.array([0]), 10, eos=1)
    assert g.tokens.tolist() == [1]
    assert len(generate(lm, np.array([0]), 0).tokens) == 0


def test_processors_run_before_truncation_and_log_probs_stay_raw():
    lm = random_markov_lm(4, seed=1)

    def ban_zero(prompt, generated, logits):
        out = logits.copy()
        out[0] = -np.inf
        return out

    g = generate(lm, np.array([0]), 30, 0, processors=[ban_zero], top_k=2)
    assert 0 not in g.tokens.tolist()
    prev = [0, *g.tokens[:-1].tolist()]
    assert np.allclose(g.log_probs, np.log(lm.transition[prev, g.tokens]))
    with pytest.raises(ValueError):
        generate(lm, np.array([0]), 1, processors=[lambda p, g, x: np.full_like(x, -np.inf)])


def test_distinct_and_repetition():
    loop = np.array([1, 2, 3] * 5)
    assert distinct_n(loop, 3) == 3 / 13
    assert repetition_rate(loop, 3) == 10 / 13
    fresh = np.arange(10)
    assert distinct_n(fresh, 2) == 1.0 and repetition_rate(fresh, 2) == 0.0
    assert distinct_n(np.array([1]), 2) == 0.0 and repetition_rate(np.array([1]), 2) == 0.0
    with pytest.raises(ValueError):
        distinct_n(fresh, 0)
