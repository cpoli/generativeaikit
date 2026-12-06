"""Likelihood-scored multiple choice."""

import numpy as np
import pytest

from generativeaikit import datasets
from generativeaikit import evaluation as ev

TEXT = datasets.shakespeare("train")[:60000]
MODEL = ev.fit_char_ngram(TEXT, 4)
QUESTIONS = ev.cloze_questions(TEXT, 80, seed=0)


def test_questions_contain_the_true_continuation():
    for ctx, ch, ans in zip(QUESTIONS.contexts, QUESTIONS.choices, QUESTIONS.answers, strict=True):
        assert len(ctx) == 80 and len(ch) == 4
        assert (ctx + ch[ans]) in TEXT
        assert all(12 <= len(c) <= 36 for c in ch)
    with pytest.raises(ValueError, match="too short"):
        ev.cloze_questions("abc", 1, seed=0)


def test_scores_by_hand():
    ctx, ch = QUESTIONS.contexts[0], QUESTIONS.choices[0]
    lp = ev.char_log_probs(MODEL, ch[1], context=ctx)
    assert abs(ev.score_choices(MODEL, ctx, ch)[1] - lp.sum()) < 1e-12
    assert abs(ev.score_choices(MODEL, ctx, ch, "mean")[1] - lp.mean()) < 1e-12
    base = ev.char_log_probs(MODEL, ch[1], context="\n").sum()
    assert abs(ev.score_choices(MODEL, ctx, ch, "pmi")[1] - (lp.sum() - base)) < 1e-12
    with pytest.raises(ValueError, match="method"):
        ev.score_choices(MODEL, ctx, ch, "max")  # type: ignore[arg-type]


def test_pmi_beats_chance_and_sum_prefers_short_options():
    lengths = np.array([[len(c) for c in ch] for ch in QUESTIONS.choices])
    by_sum = ev.evaluate_multiple_choice(MODEL, QUESTIONS, "sum")
    by_pmi = ev.evaluate_multiple_choice(MODEL, QUESTIONS, "pmi")
    assert (by_sum.predictions == lengths.argmin(1)).mean() > 0.4
    assert by_pmi.accuracy > by_sum.accuracy and by_pmi.accuracy > 0.6
    a = by_pmi.accuracy
    assert abs(by_pmi.standard_error - np.sqrt(a * (1 - a) / 80)) < 1e-12 and by_pmi.chance == 0.25
