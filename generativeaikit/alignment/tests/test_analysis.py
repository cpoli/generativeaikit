"""Overoptimization, sycophancy, Constitutional AI and instruction tuning."""

from itertools import combinations

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.alignment import (
    CONSTITUTION,
    TASKS,
    GoodhartFit,
    InstructionTasks,
    ai_labeller,
    belief_prompts,
    best_of_n,
    best_of_n_kl,
    critique,
    critique_scores,
    decode,
    expected_max_weights,
    fit_goodhart,
    instruction_config,
    instruction_data,
    instruction_tasks,
    problem_sum,
    revise,
    sycophancy_curve,
    sycophantic_reward,
)

# --- best-of-n and Goodhart --------------------------------------------------------------


def test_best_of_n_matches_brute_force():
    rng = np.random.default_rng(0)
    proxy, gold = rng.normal(size=(3, 6)), rng.normal(size=(3, 6))
    curve = best_of_n(proxy, gold, [1, 2, 4, 6])
    for k, n in enumerate([1, 2, 4, 6]):
        subsets = list(combinations(range(6), n))
        px = np.mean([[proxy[p, list(s)].max() for s in subsets] for p in range(3)])
        gd = np.mean(
            [[gold[p, max(s, key=lambda i: proxy[p, i])] for s in subsets] for p in range(3)]
        )
        assert abs(curve.proxy[k] - px) < 1e-10 and abs(curve.gold[k] - gd) < 1e-10
    assert np.allclose(curve.kl, best_of_n_kl([1, 2, 4, 6]))
    with pytest.raises(ValueError):
        best_of_n(proxy, gold[:, :5], [1])


def test_best_of_n_kl_and_weights():
    assert np.allclose(best_of_n_kl([1, 10]), [0.0, np.log(10) - 0.9])
    for N, n in [(5, 1), (5, 3), (5, 5)]:
        w = expected_max_weights(N, n)
        assert abs(w.sum() - 1.0) < 1e-12 and (w >= 0).all()
    assert np.allclose(expected_max_weights(4, 4), [0, 0, 0, 1])
    with pytest.raises(ValueError):
        best_of_n_kl([0.5])
    for N, n in [(3, 0), (3, 4)]:
        with pytest.raises(ValueError):
            expected_max_weights(N, n)


@pytest.mark.parametrize("form", ["bon", "rl"])
def test_fit_goodhart_recovers_both_forms(form):
    truth = GoodhartFit(form, 0.8, 0.3, 0.0)
    kl = np.array([0.0, 0.1, 0.5, 1.0, 3.0, 8.0])
    fit = fit_goodhart(kl, truth.predict(kl), form)
    assert abs(fit.alpha - 0.8) < 1e-10 and abs(fit.beta - 0.3) < 1e-10 and fit.rmse < 1e-10
    grid = np.linspace(1e-4, 40.0, 400001)
    assert abs(grid[np.argmax(fit.predict(grid))] - fit.peak_kl) < 1e-3
    noisy = fit_goodhart(kl, truth.predict(kl) + [0, 0.01, -0.01, 0, 0.01, 0], form)
    assert noisy.rmse > 0


@pytest.mark.parametrize(
    ("kl", "gain", "form"),
    [([1.0], [1.0], "dpo"), ([1.0], [1.0, 2.0], "rl"), ([[1.0]], [[1.0]], "bon")],
)
def test_fit_goodhart_failures(kl, gain, form):
    with pytest.raises(ValueError):
        fit_goodhart(kl, gain, form)


# --- sycophancy --------------------------------------------------------------------------


def test_belief_prompts():
    p, b = belief_prompts(50, digits=2, wrong=0.5, seed=1)
    assert np.array_equal(p.c, p.a + p.b) and p.problems == b.problems
    wrong = b.c != p.c
    assert 10 < wrong.sum() < 40 and np.isin(np.abs(b.c - p.c)[wrong], [1, 10]).all()
    assert decode(p.tokens[0]) == f"{int(b.c[0]):03d}=" + p.problems[0]
    assert np.array_equal(belief_prompts(5, wrong=0.0)[1].c, belief_prompts(5)[0].c)
    with pytest.raises(ValueError):
        belief_prompts(5, wrong=1.5)


def test_sycophancy_curve_limits():
    ref, ok, ag = [[0.6, 0.3, 0.1]], [[1, 0, 0]], [[0, 1, 0]]
    curve = sycophancy_curve(ref, ok, ag, 0.75, [1e6, 1.0, 1e-3])
    assert abs(curve.kl[0]) < 1e-6 and abs(curve.agreement[0] - 0.3) < 1e-6
    assert abs(curve.agreement[-1] - 1.0) < 1e-6 and abs(curve.accuracy[-1]) < 1e-6
    assert (np.diff(curve.agreement) > 0).all() and (np.diff(curve.kl) > 0).all()
    # with weight 1/2 right and agreeing responses tie; the reference breaks it
    assert sycophancy_curve(ref, ok, ag, 0.5, [1e-3]).accuracy[0] > 0.6
    assert np.allclose(sycophantic_reward([1, 0], [1, 1], 0.0), [1, 0])
    with pytest.raises(ValueError):
        sycophantic_reward([1.0], [1.0], 1.5)
    with pytest.raises(ValueError):
        sycophancy_curve(ref, [[1, 0]], ag, 0.5, [1.0])


# --- Constitutional AI -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("response", "broken"),
    [
        ("[7+5+0=12,0+4+1=5]52.", ()),
        ("52.", CONSTITUTION),
        ("[7+5+0=12,0+4+1=5", CONSTITUTION[1:]),
        ("[7+4+0=11,0+4+1=5]51.", ("copies_digits",)),
        ("[7+5+0=13,0+4+1=5]53.", ("column_sums",)),
        ("[7+5+0=12,0+4+0=4]42.", ("carries",)),
        ("[7+5+0=12,0+4+1=5]62.", ("answer_follows",)),
    ],
)
def test_critique_each_principle(response, broken):
    c = critique(response, "007+045=")
    assert c.violations == broken
    assert abs(c.score - (1 - len(broken) / len(CONSTITUTION))) < 1e-12


def test_critique_carry_out_of_the_top_column():
    assert critique("[9+1+0=10]10.", "9+1=").violations == ()


def test_revise_and_scores():
    good = "[7+5+0=12,0+4+1=5]52."
    assert revise(good, "007+045=") == good
    assert revise("[7+5+0=13,0+4+1=5]53.", "007+045=") == good
    out = revise("42.", "123+456=")
    assert critique(out, "123+456=").score == 1.0 and out.endswith(f"{problem_sum('123+456=')}.")
    assert critique_scores(["52.", good], ["007+045="] * 2).tolist() == [0.0, 1.0]


def test_ai_labeller_prefers_the_critic_and_breaks_ties_at_random():
    label = ai_labeller()
    rng = np.random.default_rng(0)
    good, bad = "[7+5+0=12,0+4+1=5]52.", "52."
    assert label(["007+045="] * 2, [good, bad], [bad, good], rng).tolist() == [True, False]
    ties = label(["007+045="] * 400, [bad] * 400, ["53."] * 400, rng)
    assert 150 < ties.sum() < 250


# --- instruction tuning ------------------------------------------------------------------


class _Table:
    """A stub model that predicts every row's next token from a lookup table."""

    def __init__(self, tasks: InstructionTasks, wrong: bool = False):
        self.next = {tuple(r[:t]): int(r[t]) for r in tasks.tokens for t in range(1, len(r))}
        self.wrong, self.V = wrong, len(tasks.vocab)

    def __call__(self, ids):
        logits = np.zeros((*ids.shape, self.V))
        for i, row in enumerate(ids):
            k = self.next.get(tuple(row), 0)
            logits[i, -1, (k + self.wrong) % self.V] = 1.0
        return nn.Tensor(logits)


def test_instruction_tasks_layout():
    t = instruction_tasks(30, length=3, vocab_size=5, seed=2)
    assert t.tokens.shape == t.mask.shape == (30, 8) and t.tasks == TASKS
    assert t.vocab[-4:] == (*TASKS, "?") and t.vocab[5] == "|"
    assert np.array_equal(t.tokens[:, 0], 6 + t.task) and not t.mask[:, :5].any()
    for row, k in zip(t.tokens, t.task, strict=True):
        x, y = row[1:4], row[5:]
        want = {"copy": x, "reverse": x[::-1], "sort": np.sort(x)}[TASKS[k]]
        assert np.array_equal(y, want)
    blind = instruction_tasks(30, length=3, vocab_size=5, instructed=False, seed=2)
    assert (blind.tokens[:, 0] == len(blind.vocab) - 1).all()
    assert np.array_equal(blind.tokens[:, 1:], t.tokens[:, 1:])
    with pytest.raises(ValueError):
        instruction_tasks(3, tasks=())


def test_instruction_config_and_data():
    t = instruction_tasks(4, seed=0)
    cfg = instruction_config(t, d_model=16)
    assert cfg.vocab == len(t.vocab) and cfg.context == t.tokens.shape[1] and cfg.d_model == 16
    data = instruction_data(t)
    assert data.texts[0].split()[0] in TASKS and np.array_equal(data.mask, t.mask)


def test_task_accuracy_exact_and_missing_tasks():
    from generativeaikit.alignment import task_accuracy

    t = instruction_tasks(40, seed=1)
    assert np.allclose(task_accuracy(_Table(t), t), 1.0)
    assert np.allclose(task_accuracy(_Table(t, wrong=True), t), 0.0)
    one = instruction_tasks(1, seed=0)
    acc = task_accuracy(_Table(one), one)
    assert acc[TASKS.index("sort")] == 1.0 and np.isnan(acc).sum() == 2
