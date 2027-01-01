"""Revising an answer after feedback, from a checker or from the model itself.

* Self-Refine (Madaan et al. 2023): the model writes a draft, criticises it and rewrites it,
  for several rounds.
* Huang et al. (2023): on reasoning problems the gain disappears when the feedback is the
  model's own opinion; models break as many right answers as they mend, and the
  improvements reported earlier came from a checker that knew when to stop.

A critic maps each answer to the position where the rewriting should start, or to
``None`` to leave it alone, so the two kinds of feedback share one loop.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.datasets import verify
from generativeaikit.reasoning.core.base import RefineHistory
from generativeaikit.reasoning.systems.formats import encode, scratchpad_steps, true_steps
from generativeaikit.reasoning.systems.lm import complete

__all__ = ["Critic", "checker_feedback", "self_feedback", "self_refine"]

Critic = Callable[[Sequence[str], Sequence[str]], list[int | None]]
"""Map problems and answers to where each rewriting starts, ``None`` to keep an answer."""


def checker_feedback(problems: Sequence[str], answers: Sequence[str]) -> list[int | None]:
    """External feedback: keep right answers, send wrong ones back to the first bad step.

    Parameters
    ----------
    problems
        Addition problems ``"a+b="``.
    answers
        One completion per problem, with or without a scratchpad.

    Returns
    -------
    list of int or None
        Number of characters of each answer to keep, ``None`` when the answer is right.

    Examples
    --------
    >>> checker_feedback(["17+5="] * 2, ["[7+5+0=12,1+0+1=2]22.", "[7+5+0=12,1+0+1=3]32."])
    [None, 9]
    """
    out: list[int | None] = []
    for p, a in zip(problems, answers, strict=True):
        if verify(a, p):
            out.append(None)
            continue
        keep = int(a.startswith("["))
        for i, (step, truth) in enumerate(zip(scratchpad_steps(a), true_steps(p), strict=False)):
            if step != truth:
                break
            keep += len(step) + (i > 0)
        out.append(keep)
    return out


def self_feedback(model: neural.TinyGPT, threshold: float = 0.9) -> Critic:
    """Intrinsic feedback: the model doubts the character it finds least likely.

    Parameters
    ----------
    model
        The model that judges, usually the one that wrote the answers.
    threshold
        An answer is kept when every character has at least this probability; otherwise
        it is rewritten from the start of the step that holds the least likely one.

    Returns
    -------
    callable
        A critic for :func:`self_refine`. It never sees whether an answer is right.

    Examples
    --------
    >>> from generativeaikit.reasoning.systems.lm import make_lm
    >>> self_feedback(make_lm(seed=0), threshold=0.0)(["3+4="], ["[3+4+0=7]7."])
    [None]
    """
    _validation.probability(threshold, "threshold")

    def critic(problems: Sequence[str], answers: Sequence[str]) -> list[int | None]:
        texts = [p + a for p, a in zip(problems, answers, strict=True)]
        ids = np.zeros((len(texts), max(map(len, texts))), dtype=np.int64)
        for row, text in zip(ids, texts, strict=True):
            row[: len(text)] = encode(text)
        with neural.no_grad():
            z = model(ids[:, :-1]).data
        prob = np.exp(z - z.max(axis=-1, keepdims=True))
        prob /= prob.sum(axis=-1, keepdims=True)
        chosen = np.take_along_axis(prob, ids[:, 1:, None], axis=-1)[..., 0]
        out: list[int | None] = []
        for row, p, a in zip(chosen, problems, answers, strict=True):
            mine = row[len(p) - 1 : len(p) + len(a) - 1]
            worst = int(mine.argmin())
            if mine[worst] >= threshold:
                out.append(None)
            else:
                out.append(max(a.rfind(mark, 0, worst) for mark in "[,]") + 1)
        return out

    return critic


def self_refine(
    model: neural.TinyGPT,
    problems: Sequence[str],
    drafts: Sequence[str],
    critic: Critic,
    rounds: int = 3,
    temperature: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> RefineHistory:
    """Criticise and rewrite a batch of answers for several rounds.

    Parameters
    ----------
    model
        The model that rewrites.
    problems
        Addition problems ``"a+b="``.
    drafts
        One first answer per problem.
    critic
        :func:`checker_feedback`, or the result of :func:`self_feedback`.
    rounds
        Number of rounds.
    temperature
        Sampling temperature of the rewriting.
    seed
        Seed of the rewriting.

    Returns
    -------
    RefineHistory
        Accuracy per round, with the answers fixed and broken by each.

    References
    ----------
    Madaan, A. et al. (2023). Self-Refine: iterative refinement with self-feedback.
    arXiv:2303.17651.

    Huang, J. et al. (2024). Large language models cannot self-correct reasoning yet.
    ICLR. arXiv:2310.01798.

    Examples
    --------
    >>> from generativeaikit.reasoning.systems.lm import make_lm
    >>> h = self_refine(make_lm(seed=0), ["3+4="], ["[3+4+0=7]7."], checker_feedback, rounds=1)
    >>> h.accuracy.tolist(), h.completions
    ([1.0, 1.0], ('[3+4+0=7]7.',))
    """
    _validation.integer(rounds, "rounds", 1)
    rng = np.random.default_rng(seed)
    answers = list(drafts)
    right = np.array([verify(a, p) for a, p in zip(answers, problems, strict=True)])
    accuracy, fixed, broken = [float(right.mean())], [], []
    for _ in range(rounds):
        keep = critic(problems, answers)
        kept = {i: answers[i][:k] for i, k in enumerate(keep) if k is not None}
        tails = complete(
            model,
            [problems[i] + head for i, head in kept.items()],
            max_new=None,
            temperature=temperature,
            seed=int(rng.integers(2**31)),
        )
        for (i, head), tail in zip(kept.items(), tails, strict=True):
            answers[i] = head + tail
        now = np.array([verify(a, p) for a, p in zip(answers, problems, strict=True)])
        fixed.append(int((now & ~right).sum()))
        broken.append(int((right & ~now).sum()))
        right = now
        accuracy.append(float(right.mean()))
    return RefineHistory(np.array(accuracy), np.array(fixed), np.array(broken), tuple(answers))
