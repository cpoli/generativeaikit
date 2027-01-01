"""Constitutional AI and RLAIF with a rule-based critic.

The *constitution* is a list of principles about how a good addition response looks:
it shows its work, the work is well formed, it copies the digits of the problem, every
column sum and carry is right, and the answer follows from the work. A rule-based critic
checks each principle (standing in for the model critiquing itself), a reviser rewrites
the response to satisfy them, and :func:`ai_labeller` turns the critic into the AI
feedback that replaces human labels (Bai et al. 2022).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit.alignment.core.base import Critique
from generativeaikit.alignment.systems.pipeline import scratchpad_text
from generativeaikit.alignment.systems.preferences import Labeller
from generativeaikit.alignment.systems.rewards import final_answer

BoolArray = npt.NDArray[np.bool_]
FloatArray = npt.NDArray[np.float64]

__all__ = ["CONSTITUTION", "ai_labeller", "critique", "critique_scores", "revise"]

CONSTITUTION = (
    "shows_work",
    "well_formed",
    "copies_digits",
    "column_sums",
    "carries",
    "answer_follows",
)
"""tuple of str: The principles :func:`critique` checks, in order."""

_PAD = re.compile(r"^\[(\d\+\d\+\d=\d+(?:,\d\+\d\+\d=\d+)*)\](\d+)\.?$")
_STEP = re.compile(r"(\d)\+(\d)\+(\d)=(\d+)")


def _columns(problem: str) -> list[tuple[int, int]]:
    a, b = (str(int(s))[::-1] for s in problem.rstrip("=").split("+"))
    return [
        (int(a[i]) if i < len(a) else 0, int(b[i]) if i < len(b) else 0)
        for i in range(max(len(a), len(b)))
    ]


def critique(response: str, problem: str) -> Critique:
    """Check ``response`` to ``problem`` against :data:`CONSTITUTION`.

    A response that does not show well-formed work breaks every principle about the
    work as well.

    Parameters
    ----------
    response
        The response text, such as ``"52."`` or a scratchpad and its answer.
    problem
        The prompt text, such as ``"007+045="``.

    Returns
    -------
    generativeaikit.alignment.core.base.Critique
        The broken principles, in the order of :data:`CONSTITUTION`, and the fraction kept.

    Examples
    --------
    >>> critique("[7+5+0=12,0+4+1=5]52.", "007+045=").score
    1.0
    >>> critique("[7+5+0=12,0+4+0=4]42.", "007+045=").violations
    ('carries',)
    >>> critique("52.", "007+045=").violations[:2]
    ('shows_work', 'well_formed')

    References
    ----------
    Y. Bai et al., "Constitutional AI: harmlessness from AI feedback", arXiv:2212.08073,
    2022, sec. 3.
    """
    ok = dict.fromkeys(CONSTITUTION, False)
    ok["shows_work"] = response.startswith("[")
    match = _PAD.match(response)
    if match is not None:
        ok["well_formed"] = True
        steps = [tuple(int(v) for v in s) for s in _STEP.findall(match.group(1))]
        ok["copies_digits"] = [(a, b) for a, b, _, _ in steps] == _columns(problem)
        ok["column_sums"] = all(a + b + c == s for a, b, c, s in steps)
        carry = [0] + [s // 10 for *_, s in steps[:-1]]
        ok["carries"] = all(c == k for (_, _, c, _), k in zip(steps, carry, strict=True))
        digits = "".join(str(s % 10) for *_, s in steps[::-1])
        implied = int(str(steps[-1][3] // 10) + digits)
        ok["answer_follows"] = final_answer(response) == implied
    violations = tuple(k for k in CONSTITUTION if not ok[k])
    return Critique(violations, 1.0 - len(violations) / len(CONSTITUTION))


def critique_scores(responses: Sequence[str], problems: Sequence[str]) -> FloatArray:
    """:func:`critique` scores of many responses: a
    :data:`~generativeaikit.alignment.systems.rl.RewardFn`.

    Parameters
    ----------
    responses
        The ``n`` response texts.
    problems
        The prompt text of each response, same length as ``responses``.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` scores in ``[0, 1]``; 1 breaks no principle.

    Examples
    --------
    >>> critique_scores(["52.", "[7+5+0=12,0+4+1=5]52."], ["007+045="] * 2).round(3).tolist()
    [0.0, 1.0]
    """
    return np.array(
        [critique(r, p).score for r, p in zip(responses, problems, strict=True)],
        dtype=np.float64,
    )


def revise(response: str, problem: str) -> str:
    """Rewrite ``response`` so that it breaks no principle.

    A response that already satisfies the constitution is returned unchanged; any other
    is rewritten as the column-by-column work for ``problem``, the revision the
    supervised stage of Constitutional AI fine-tunes on.

    Parameters
    ----------
    response
        The response text, such as ``"52."`` or a scratchpad and its answer.
    problem
        The prompt text, such as ``"007+045="``.

    Returns
    -------
    str
        ``response`` itself, or a correct scratchpad with its answer.

    Examples
    --------
    >>> revise("[7+5+0=12,0+4+0=4]42.", "007+045=")
    '[7+5+0=12,0+4+1=5]52.'
    """
    if not critique(response, problem).violations:
        return response
    a, b = (int(s) for s in problem.rstrip("=").split("+"))
    return scratchpad_text(a, b)


def ai_labeller() -> Labeller:
    """A labeller preferring the response the critic scores higher (ties at random).

    This is RLAIF: the comparisons that train a reward model or DPO come from the critic
    instead of a human.

    Returns
    -------
    callable
        A :data:`~generativeaikit.alignment.systems.preferences.Labeller` for
        :func:`~generativeaikit.alignment.collect_preferences`.

    References
    ----------
    H. Lee et al., "RLAIF vs. RLHF: scaling reinforcement learning from human feedback
    with AI feedback", *ICML*, 2024 (arXiv:2309.00267, 2023).
    """

    def label(
        problems: Sequence[str], a: Sequence[str], b: Sequence[str], rng: np.random.Generator
    ) -> BoolArray:
        d = critique_scores(a, problems) - critique_scores(b, problems)
        out: BoolArray = np.where(d == 0, rng.random(len(problems)) < 0.5, d > 0)
        return out

    return label
