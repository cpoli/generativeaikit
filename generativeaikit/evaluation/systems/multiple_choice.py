"""MMLU-style multiple-choice evaluation by comparing option likelihoods.

Questions here are cloze items cut from Shakespeare: given a stem, pick the true
continuation from four spans of the play. A character n-gram model scores each
option. Unlike an LLM it cannot use few-shot demonstrations or follow an
instruction, so only the likelihood-scoring half of the method carries over.

D. Hendrycks et al., "Measuring massive multitask language understanding",
*ICLR* (2021; arXiv:2009.03300, 2020).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import (
    CharNGramModel,
    ClozeQuestions,
    MultipleChoiceResult,
)
from generativeaikit.evaluation.systems.perplexity import char_log_probs

__all__ = ["cloze_questions", "evaluate_multiple_choice", "score_choices"]

Method = Literal["sum", "mean", "pmi"]


def cloze_questions(
    text: str,
    n: int,
    seed: int,
    context_chars: int = 80,
    n_choices: int = 4,
    min_length: int = 12,
    max_length: int = 36,
) -> ClozeQuestions:
    """``n`` questions: a stem, its true continuation and random spans as distractors.

    Option lengths vary between ``min_length`` and ``max_length`` characters, which
    is what makes summed log-likelihood favour short options.

    Parameters
    ----------
    text : str
        Source text, at least twice ``context_chars + max_length`` long.
    n : int
        Number of questions.
    seed : int
        Seed of the random generator.
    context_chars : int, default 80
        Length of each stem, in characters.
    n_choices : int, default 4
        Options per question, the true one included.
    min_length : int, default 12
        Shortest option, in characters.
    max_length : int, default 36
        Longest option, in characters.

    Returns
    -------
    ClozeQuestions
        Stems, options and the index of each true option.
    """
    v.integer(n, "n", 1)
    v.seed(seed)
    v.integer(n_choices, "n_choices", 2)
    v.integer(min_length, "min_length", 1)
    v.integer(max_length, "max_length", min_length)
    span = context_chars + max_length
    if len(text) < 2 * span:
        raise ValueError("text too short")
    rng = np.random.default_rng(seed)
    contexts, choices = [], []
    answers = rng.integers(n_choices, size=n).astype(np.int64)
    for q in range(n):
        start = int(rng.integers(len(text) - span))
        contexts.append(text[start : start + context_chars])
        options = []
        for c in range(n_choices):
            length = int(rng.integers(min_length, max_length + 1))
            if c == answers[q]:
                at = start + context_chars
            else:
                at = int(rng.integers(len(text) - length))
            options.append(text[at : at + length])
        choices.append(tuple(options))
    return ClozeQuestions(tuple(contexts), tuple(choices), answers)


def score_choices(
    model: CharNGramModel, context: str, choices: Sequence[str], method: Method = "sum"
) -> np.ndarray:
    """Log-likelihood score of each option given the stem.

    ``"sum"`` is the total log-probability, ``"mean"`` divides by length, and
    ``"pmi"`` subtracts the option's log-probability after a bare newline, so
    options that are likely anywhere get no credit for it.

    Parameters
    ----------
    model : CharNGramModel
        Fitted character model from :func:`fit_char_ngram`.
    context : str
        The stem.
    choices : sequence of str
        The options.
    method : {"sum", "mean", "pmi"}, default "sum"
        How to score an option.

    Returns
    -------
    numpy.ndarray
        ``(len(choices),)`` scores; the highest is the answer.
    """
    if method not in ("sum", "mean", "pmi"):
        raise ValueError("method must be 'sum', 'mean' or 'pmi'")
    scores = []
    for choice in choices:
        lp = char_log_probs(model, choice, context=context)
        if method == "sum":
            scores.append(lp.sum())
        elif method == "mean":
            scores.append(lp.mean())
        else:
            scores.append(lp.sum() - char_log_probs(model, choice, context="\n").sum())
    return np.array(scores)


def evaluate_multiple_choice(
    model: CharNGramModel, questions: ClozeQuestions, method: Method = "sum"
) -> MultipleChoiceResult:
    """Pick the top-scoring option per question; report accuracy and its standard error.

    Parameters
    ----------
    model : CharNGramModel
        Fitted character model from :func:`fit_char_ngram`.
    questions : ClozeQuestions
        Questions from :func:`cloze_questions`.
    method : {"sum", "mean", "pmi"}, default "sum"
        How to score an option; see :func:`score_choices`.

    Returns
    -------
    MultipleChoiceResult
        The accuracy, its standard error and the choices made.
    """
    preds = np.array(
        [
            int(np.argmax(score_choices(model, c, ch, method)))
            for c, ch in zip(questions.contexts, questions.choices, strict=True)
        ],
        dtype=np.int64,
    )
    acc = float((preds == questions.answers).mean())
    se = float(np.sqrt(acc * (1 - acc) / len(preds)))
    return MultipleChoiceResult(acc, se, preds, 1 / len(questions.choices[0]))
