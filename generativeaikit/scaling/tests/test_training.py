"""Tiny-model sweeps, emergence metrics, test-time sampling and grokking."""

from __future__ import annotations

from math import comb

import numpy as np
import pytest

from generativeaikit import datasets
from generativeaikit.scaling import (
    AnswerScores,
    best_of_n_accuracy,
    exact_match,
    image_corpus,
    isoflop_plan,
    majority_vote_accuracy,
    make_model,
    math_corpus,
    pass_at_k,
    reversed_corpus,
    run_sweep,
    sample_answers,
    score_answers,
    text_corpus,
    token_accuracy,
    token_log_likelihood,
    train_arithmetic,
    train_grokking,
    train_lm,
)


def test_text_corpus_is_the_shakespeare_split() -> None:
    c = text_corpus()
    assert c.vocab_size == 84
    assert c.val.size == len(datasets.shakespeare("val"))
    assert c.train.max() < 84


def test_image_corpus_layout() -> None:
    c = image_corpus(30, levels=4, seed=1)
    rows = np.concatenate([c.train, c.val]).reshape(30, 65)
    assert np.all(rows[:, -1] == 4) and rows[:, :-1].max() < 4
    assert c.val.size == 3 * 65


def test_math_corpus_decodes_to_problems() -> None:
    c = math_corpus(10, digits=1, seed=2)
    chars = datasets.ARITHMETIC_CHARS
    text = "".join(chars[i] for i in c.train)
    problems = datasets.arithmetic(10, 1, "+", seed=2)
    assert text.startswith(problems.problems[0] + problems.answers[0])


def test_reversed_corpus_keeps_symbol_counts() -> None:
    c = math_corpus(20, digits=1)
    r = reversed_corpus(c)
    assert r.vocab_size == c.vocab_size and r.val.size == c.val.size
    assert np.all(np.bincount(r.train, minlength=17) == np.bincount(c.train, minlength=17))
    assert np.all(r.val[::-1] == c.val)


def test_make_model_counts_non_embedding_parameters() -> None:
    # per block: attention 4 d^2 + 4 d, MLP 8 d^2 + 5 d, two layer norms 4 d; final norm 2 d
    d = 8
    assert make_model(17, d).non_embedding_parameters() == 2 * (12 * d * d + 13 * d) + 2 * d


def test_train_lm_learns_and_fine_tuning_starts_ahead() -> None:
    c = math_corpus(300, digits=1)
    run = train_lm(c, 8, 40, context=8, batch=8, eval_windows=16)
    assert run.val_loss < run.train_loss[0] - 0.2
    assert run.tokens == 40 * 8 * 8 and run.head_params == 8 * 17
    tuned = train_lm(c, 8, 1, context=8, batch=8, init=run.model, eval_windows=16)
    assert tuned.train_loss[0] < run.train_loss[0] - 0.2


def test_train_lm_on_a_repeated_prefix() -> None:
    c = math_corpus(300, digits=1)
    run = train_lm(c, 8, 4, context=8, batch=4, unique_tokens=50, eval_windows=4)
    assert run.tokens == 4 * 4 * 8
    with pytest.raises(ValueError, match="unique_tokens"):
        train_lm(c, 8, 4, context=8, unique_tokens=9)


def test_isoflop_plan_spends_the_budget() -> None:
    plan = isoflop_plan([8, 16, 400], [1e9], 17, context=8, batch=4, max_steps=10**6)
    assert [d for d, _, _ in plan] == [8, 16]  # d=400 would need under 16 steps
    for d, steps, C in plan:
        N = make_model(17, d, context=8).non_embedding_parameters()
        assert abs(6 * N * steps * 32 / C - 1) < 0.01


def test_run_sweep_logs_every_run() -> None:
    lines: list[str] = []
    s = run_sweep(
        math_corpus(100, digits=1),
        [(8, 3, 5.0), (12, 3, 5.0)],
        log=lines.append,
        context=8,
        batch=4,
        eval_windows=4,
    )
    assert len(s) == 2 and len(lines) == 2 and lines[1].startswith("d_model=12")
    assert np.all(s.budget == 5.0)
    quiet = run_sweep(math_corpus(100, digits=1), [(8, 3, 5.0)], context=8, batch=4, eval_windows=4)
    assert quiet.loss[0] == s.loss[0]


@pytest.fixture(scope="module")
def arithmetic_model() -> tuple[datasets.ArithmeticProblems, object]:
    p = datasets.arithmetic(200, 1, seed=0)
    return p, train_arithmetic(p, 16, 150, batch=32, lr=1e-2)


def test_emergence_metrics_are_ordered(arithmetic_model: tuple) -> None:
    p, model = arithmetic_model
    s = score_answers(model, p)
    em, tok = exact_match(s), token_accuracy(s)
    # every token right implies the problem right: exact match <= token accuracy, and
    # it is at most the product bound p^L of independent tokens would allow
    assert 0 <= em <= tok <= 1 and tok > 0.5
    ll = token_log_likelihood(s)
    assert ll.shape == (200,) and np.all(ll <= 0)
    assert np.all(s.prob[~s.mask] == 1.0)


def test_greedy_sampling_reproduces_exact_match(arithmetic_model: tuple) -> None:
    p, model = arithmetic_model
    answers, logp = sample_answers(model, p, 1, temperature=1e-6)
    solved = [datasets.verify(a, q) for a, q in zip(answers[:, 0], p.problems, strict=True)]
    assert abs(np.mean(solved) - exact_match(score_answers(model, p))) < 1e-12
    assert np.all(logp <= 0)


def test_sampling_respects_max_tokens(arithmetic_model: tuple) -> None:
    p, model = arithmetic_model
    answers, _ = sample_answers(model, p, 4, max_tokens=1, seed=5)
    assert answers.shape == (200, 4) and max(len(a) for a in answers.ravel()) == 1


def test_pass_at_k_matches_the_combinatorial_definition() -> None:
    n, k = 12, 4
    c = np.arange(n + 1)
    expected = [1 - comb(n - ci, k) / comb(n, k) for ci in c]
    assert np.allclose(pass_at_k(n, c, k), expected)
    with pytest.raises(ValueError, match="exceed"):
        pass_at_k(3, 1, 4)
    with pytest.raises(ValueError, match=r"\[0, n\]"):
        pass_at_k(3, 4, 1)


def test_selection_rules() -> None:
    answers = np.array([["1.", "2.", "2.", "3.", "3.", "3."]])
    ok = answers == "3."
    assert majority_vote_accuracy(answers, ok, 6) == 1.0
    assert majority_vote_accuracy(answers, ok, 3) == 0.5
    scores = np.array([[0.0, 5.0, 1.0, 2.0, 0.0, 0.0]])
    assert best_of_n_accuracy(ok, scores, 3) == 0.5
    # one block of six: the verifier's top score (index 1, "2.") is wrong
    assert best_of_n_accuracy(ok, scores, 6) == 0.0
    assert best_of_n_accuracy(ok, np.arange(6.0)[None, :], 6) == 1.0
    with pytest.raises(ValueError, match="samples per problem"):
        best_of_n_accuracy(ok, scores, 7)


def test_exact_match_counts_fully_masked_rows_as_solved() -> None:
    s = AnswerScores(np.ones((1, 2)), np.zeros((1, 2), bool), np.array([[False, False]]))
    assert exact_match(s) == 1.0


def test_grokking_records_curves_and_weight_decay_shrinks_weights() -> None:
    kw = {"train_fraction": 0.5, "steps": 30, "d_model": 8, "n_heads": 2, "eval_every": 15}
    decayed = train_grokking(7, weight_decay=5.0, **kw)
    plain = train_grokking(7, weight_decay=0.0, **kw)
    assert decayed.steps.tolist() == [0, 15, 30]
    assert decayed.weight_norm[0] == plain.weight_norm[0]
    assert decayed.weight_norm[-1] < plain.weight_norm[-1]
    assert decayed.train_loss[-1] < decayed.train_loss[0]
    # chance accuracy at initialization is about 1 / p
    assert decayed.val_acc[0] < 0.5
    with pytest.raises(ValueError, match="weight_decay"):
        train_grokking(7, weight_decay=-1.0)
