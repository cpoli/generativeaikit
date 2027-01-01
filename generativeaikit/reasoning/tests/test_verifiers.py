"""Self-consistency, outcome and process verifiers, and best-of-n selection."""

import numpy as np
import pytest

from generativeaikit.reasoning import utils
from generativeaikit.reasoning.systems import verifiers as V
from generativeaikit.reasoning.systems.formats import addition


def _samples():
    return V.SampledSolutions(
        ("17+5=", "3+4="),
        (
            ("[7+5+0=12,1+0+1=2]22.", "[7+5+0=12,1+0+1=3]32.", "23."),
            ("[3+4+0=7]8.", "[3+4+0=7]7.", "[3+4+0=7,0+0+0=0]7."),
        ),
        np.array([[True, False, False], [False, True, True]]),
    )


def test_majority_vote_breaks_ties_by_first_seen():
    assert V.majority_vote(["5.", "[x]6.", "6.", "5."]) == "5"
    with pytest.raises(ValueError, match="at least one"):
        V.majority_vote([])


def test_outcome_targets_label_every_completion_position():
    t = V.outcome_targets(_samples())
    assert t.labels.shape == t.tokens.shape == (6, 26)
    for row, ok, (_p, c) in zip(
        t.labels,
        _samples().correct.ravel(),
        [
            (p, c)
            for p, g in zip(_samples().problems, _samples().completions, strict=True)
            for c in g
        ],
        strict=True,
    ):
        kept = row[row >= 0]
        assert len(kept) == len(c) and set(kept.tolist()) == {int(ok)}


def test_process_targets_follow_the_first_wrong_step():
    t = V.process_targets(_samples())
    labels = [[int(y) for y in row if y >= 0] for row in t.labels]
    assert labels[0] == [1, 1, 1]
    assert labels[1] == [1, 0, 0]
    assert labels[2] == [0]  # no scratchpad: only the answer is judged
    assert labels[3] == [1, 0]  # right step, wrong answer
    assert labels[5] == [1, 0, 0]  # an extra step beyond the true ones is bad
    # An unclosed scratchpad that ran out of characters has no step label past its end.
    cut = V.SampledSolutions(("3+4=",), (("[3+4+0=7",),), np.array([[False]]))
    assert [int(y) for y in V.process_targets(cut).labels[0] if y >= 0] == [0]


def test_rollout_targets_agree_with_the_true_steps():
    model = utils.load_model("scratch")
    s = V.sample_solutions(model, addition(40, 2, seed=5)[0], 2, temperature=1.5, seed=0)
    true, auto = V.process_targets(s), V.rollout_targets(model, s, n=2, seed=0)
    labelled = true.labels >= 0
    assert np.array_equal(labelled, auto.labels >= 0)
    assert np.mean(true.labels[labelled] == auto.labels[labelled]) > 0.85


def test_scorers_train_and_select():
    s = _samples()
    for kind, targets in (("outcome", V.outcome_targets(s)), ("process", V.process_targets(s))):
        model = V.ScoreModel(d_model=16, n_layers=1, n_heads=2, context=32, seed=0)
        out = V.train_scorer(model, targets, steps=40, batch=6, lr=1e-2, seed=0)
        assert out.losses[-5:].mean() < out.losses[:5].mean()
        scores = V.score_solutions(model, s, kind)
        assert scores.shape == (2, 3) and np.all(scores <= 0)
    with pytest.raises(ValueError, match="kind"):
        V.score_solutions(model, s, "both")  # type: ignore[arg-type]


def test_best_of_n_rules():
    s = _samples()
    oracle_scores = s.correct.astype(float)
    b = V.best_of_n(s, [1, 3, 2], {"perfect": oracle_scores})
    assert b.ns.tolist() == [1, 2, 3]
    assert np.allclose(b.accuracy["perfect"], b.accuracy["oracle"])
    assert np.allclose(b.accuracy["oracle"], [0.5, 1.0, 1.0])
    assert np.allclose(b.accuracy["random"], [0.5, 0.5, 0.5])
    assert np.allclose(b.accuracy["majority"], [0.5, 0.5, 1.0])  # 7 wins 2-1 at n = 3
    for bad in ([], [0], [4]):
        with pytest.raises(ValueError, match="between 1"):
            V.best_of_n(s, bad)


def test_sampling_and_self_consistency(tiny_lm):
    model = tiny_lm()
    s = V.sample_solutions(model, ["1+2=", "3+4="], n=3, max_new=6, seed=0)
    assert s.correct.shape == (2, 3) and len(s.completions[1]) == 3
    sc = V.self_consistency(model, ["1+2=", "3+4="], [2, 1], max_new=6, seed=0)
    assert sc.ks.tolist() == [1, 2]
    assert 0.0 <= sc.greedy_accuracy <= 1.0 and 0.0 <= sc.sample_accuracy <= 1.0
    with pytest.raises(ValueError, match="positive"):
        V.self_consistency(model, ["1+2="], [0])


def test_from_generator_copies_weights_independently():
    from generativeaikit.reasoning.systems.lm import make_lm

    gen = make_lm(d_model=16, n_layers=1, n_heads=2, context=8, seed=3)
    v = V.ScoreModel.from_generator(gen)
    w = v.lm.state_dict()["tok.weight"]
    assert np.allclose(w, gen.state_dict()["tok.weight"])
    assert v.lm.config.context == 8
    v.lm.state_dict()["tok.weight"][0, 0] += 1.0  # a copy, not shared storage
    assert np.allclose(
        gen.state_dict()["tok.weight"], make_lm(16, 1, 2, 8, 3).state_dict()["tok.weight"]
    )
