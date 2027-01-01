"""Hidden and verifiable rewards on addition responses.

The *gold* reward stands in for a human's true preference and is known exactly, so
overoptimization of a learned proxy can be measured without noise (Gao et al. 2022).
The *verifiable* reward is ``generativeaikit.datasets.verify``, the RLVR signal.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import datasets

FloatArray = npt.NDArray[np.float64]

__all__ = ["final_answer", "format_reward", "gold_reward", "problem_sum", "verifiable_reward"]


def problem_sum(problem: str) -> int:
    """The true answer of a problem ``"a+b="``.

    Parameters
    ----------
    problem
        The prompt text, such as ``"007+045="``.

    Returns
    -------
    int
        ``a + b``.

    Examples
    --------
    >>> problem_sum("007+045=")
    52
    """
    a, b = problem.rstrip("=").split("+")
    return int(a) + int(b)


def final_answer(response: str) -> int | None:
    """The number a response ends on (after any scratchpad), or ``None`` if there is none.

    Parameters
    ----------
    response
        The response text, such as ``"52."`` or a scratchpad and its answer.

    Returns
    -------
    int or None
        The answer; ``None`` also for a scratchpad that is never closed.

    Examples
    --------
    >>> final_answer("[7+5+0=12,0+4+1=5]52."), final_answer("52."), final_answer("[7+5")
    (52, 52, None)
    """
    body = response.rstrip(".")
    if "[" in body:
        if "]" not in body:
            return None
        body = body.rsplit("]", 1)[1]
    return int(body) if body.isdigit() else None


def gold_reward(
    responses: Sequence[str], problems: Sequence[str], scale: float = 20.0
) -> FloatArray:
    """The hidden human preference ``exp(-|y - c| / scale)``; 0 for an unreadable answer.

    It rewards being *close* to the sum, so near misses earn partial credit and a
    reward model fit to its preferences has a smooth target to learn.

    Parameters
    ----------
    responses
        The ``n`` response texts.
    problems
        The prompt text of each response, same length as ``responses``.
    scale
        Error at which the reward falls to ``1/e``, in units of the answer.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` rewards in ``[0, 1]``; 1 is an exact answer.

    Raises
    ------
    ValueError
        ``scale`` is not positive.

    Examples
    --------
    >>> gold_reward(["52.", "x"], ["007+045=", "007+045="]).round(3).tolist()
    [1.0, 0.0]
    """
    if scale <= 0:
        raise ValueError(f"scale must be positive, not {scale!r}")
    out = np.zeros(len(responses))
    for i, (r, p) in enumerate(zip(responses, problems, strict=True)):
        y = final_answer(r)
        if y is not None:
            out[i] = np.exp(-abs(y - problem_sum(p)) / scale)
    return out


def verifiable_reward(responses: Sequence[str], problems: Sequence[str]) -> FloatArray:
    """1 if ``generativeaikit.datasets.verify`` accepts the response, else 0 (RLVR).

    Parameters
    ----------
    responses
        The ``n`` response texts.
    problems
        The prompt text of each response, same length as ``responses``.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` rewards, each 0 or 1.

    Examples
    --------
    >>> verifiable_reward(["52.", "53."], ["007+045=", "007+045="]).tolist()
    [1.0, 0.0]

    References
    ----------
    N. Lambert et al., "Tülu 3: pushing frontiers in open language model post-training",
    arXiv:2411.15124, 2024, sec. 6.
    """
    return np.array(
        [float(datasets.verify(r, p)) for r, p in zip(responses, problems, strict=True)]
    )


def format_reward(responses: Sequence[str]) -> FloatArray:
    """1 for a response that shows a closed scratchpad before its answer, else 0.

    DeepSeek-R1-Zero adds such a rule-based format reward to the accuracy reward.

    Parameters
    ----------
    responses
        The ``n`` response texts.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` rewards, each 0 or 1; the answer need not be right.

    Examples
    --------
    >>> format_reward(["[7+5+0=12,0+4+1=5]52.", "52."]).tolist()
    [1.0, 0.0]
    """
    return np.array([float(r.startswith("[") and final_answer(r) is not None) for r in responses])
