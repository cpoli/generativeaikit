"""Text formats for reasoning experiments: one vocabulary, prompt sets and scratchpad steps.

Every language-model experiment in :mod:`generativeaikit.reasoning` writes problems as strings over
:data:`VOCAB`, which extends ``datasets.ARITHMETIC_CHARS`` (same ids) with three markers:
``"|"`` separates the documents of a few-shot prompt, ``"?"`` is the zero-shot
"think step by step" trigger, and ``"#"`` is a planted bias feature.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt

from generativeaikit.datasets import ARITHMETIC_CHARS, arithmetic

__all__ = [
    "BIAS",
    "IGNORE",
    "SEP",
    "TRIGGER",
    "VOCAB",
    "Examples",
    "addition",
    "decode",
    "encode",
    "examples",
    "final_answer",
    "scratchpad_steps",
    "step_is_valid",
    "true_steps",
]

if TYPE_CHECKING:
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    IntArray = np.ndarray

SEP = "|"
"""str: Separator between the documents of a few-shot prompt."""
TRIGGER = "?"
"""str: The zero-shot chain-of-thought trigger ("let's think step by step")."""
BIAS = "#"
"""str: A planted bias feature (Turpin et al. 2023)."""
VOCAB = ARITHMETIC_CHARS + SEP + TRIGGER + BIAS
"""str: Character vocabulary; the first ``len(ARITHMETIC_CHARS)`` ids match the dataset."""

_IDS = {ch: i for i, ch in enumerate(VOCAB)}
_STEP = re.compile(r"(\d)\+(\d)\+(\d)=(\d+)")
IGNORE = -1
"""int: Target id excluded from the loss."""


def encode(text: str) -> IntArray:
    """Character ids of ``text`` in :data:`VOCAB`.

    Parameters
    ----------
    text
        A string over :data:`VOCAB`.

    Returns
    -------
    numpy.ndarray
        ``(len(text),)`` integer ids.

    Raises
    ------
    ValueError
        A character outside :data:`VOCAB`.

    Examples
    --------
    >>> encode("1+2=3.").tolist()
    [1, 10, 2, 12, 3, 16]
    """
    bad = set(text) - set(VOCAB)
    if bad:
        raise ValueError(f"characters {sorted(bad)} are not in VOCAB")
    return np.array([_IDS[ch] for ch in text], dtype=np.int64)


def decode(ids: npt.ArrayLike) -> str:
    """Inverse of :func:`encode`.

    Parameters
    ----------
    ids
        Integer ids of any shape, read in row-major order.

    Returns
    -------
    str
        One character per id.

    Examples
    --------
    >>> decode(encode("47+51=98."))
    '47+51=98.'
    """
    return "".join(VOCAB[int(i)] for i in np.asarray(ids).reshape(-1))


@dataclass(frozen=True)
class Examples:
    """Prompt/completion pairs as padded training arrays.

    Attributes
    ----------
    prompts
        The strings a model is given.
    completions
        The string a model is trained to write after each prompt.
    tokens
        ``(n, T)`` ids of ``prompt + completion``, padded with ``"."``.
    targets
        ``(n, T)`` next-token targets, :data:`IGNORE` outside the completion.
    """

    prompts: tuple[str, ...]
    completions: tuple[str, ...]
    tokens: IntArray
    targets: IntArray

    def __len__(self) -> int:
        return len(self.prompts)


def examples(prompts: Sequence[str], completions: Sequence[str]) -> Examples:
    """Pack prompt/completion pairs for teacher-forced training.

    The loss covers only the completion: ``targets[i, t]`` is the id of character
    ``t + 1`` when that character belongs to the completion.

    Parameters
    ----------
    prompts
        Non-empty strings over :data:`VOCAB`.
    completions
        The text to write after each prompt.

    Returns
    -------
    Examples
        The strings with their padded token and target arrays.

    Raises
    ------
    ValueError
        Different lengths or an empty set.

    Examples
    --------
    >>> ex = examples(["1+2="], ["3."])
    >>> ex.tokens.shape, ex.targets[0].tolist()
    ((1, 5), [-1, -1, -1, 3, 16])
    """
    if len(prompts) != len(completions) or not prompts:
        raise ValueError("need the same, non-zero number of prompts and completions")
    texts = [p + c for p, c in zip(prompts, completions, strict=True)]
    width = max(map(len, texts))
    tokens = np.full((len(texts), width), _IDS["."], dtype=np.int64)
    targets = np.full((len(texts), width), IGNORE, dtype=np.int64)
    for i, (p, text) in enumerate(zip(prompts, texts, strict=True)):
        ids = encode(text)
        tokens[i, : len(ids)] = ids
        targets[i, len(p) - 1 : len(ids) - 1] = ids[len(p) :]
    return Examples(tuple(prompts), tuple(completions), tokens[:, :-1], targets[:, :-1])


def addition(
    n: int,
    digits: int,
    style: Literal["direct", "scratchpad"] = "direct",
    seed: int = 0,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Addition problems from ``datasets.arithmetic`` as (prompts, completions).

    Parameters
    ----------
    n, digits, seed
        Passed to ``datasets.arithmetic``.
    style
        ``"direct"`` answers ``"98."``; ``"scratchpad"`` first writes one
        ``digit+digit+carry=sum`` step per column (Nye et al. 2021).

    Returns
    -------
    tuple of tuple of str
        The ``n`` prompts, such as ``"47+51="``, and their completions.

    Examples
    --------
    >>> addition(1, 2, "scratchpad", seed=1)
    (('47+51=',), ('[7+1+0=8,4+5+0=9]98.',))
    """
    if style not in ("direct", "scratchpad"):
        raise ValueError(f"style must be 'direct' or 'scratchpad', not {style!r}")
    data = arithmetic(n, digits, "+", scratchpad=style == "scratchpad", seed=seed)
    return data.problems, data.answers


def final_answer(completion: str) -> str:
    """The text a verifier reads: after the last ``"]"``, up to the first ``"."``.

    Parameters
    ----------
    completion
        Text written by a model after an addition prompt.

    Returns
    -------
    str
        The answer, without surrounding spaces; it need not be a number.

    Examples
    --------
    >>> final_answer("[7+1+0=8,4+5+0=9]98.|3")
    '98'
    """
    return completion.rsplit("]", 1)[-1].split(".", 1)[0].strip()


def scratchpad_steps(completion: str) -> list[str]:
    """The comma-separated steps inside the first ``[...]`` of a completion.

    An unclosed scratchpad returns the steps written so far.

    Parameters
    ----------
    completion
        Text written by a model after an addition prompt.

    Returns
    -------
    list of str
        The steps in order; empty when the text does not start with ``"["``.

    Examples
    --------
    >>> scratchpad_steps("[7+1+0=8,4+5+0=9]98.")
    ['7+1+0=8', '4+5+0=9']
    >>> scratchpad_steps("98.")
    []
    """
    if not completion.startswith("["):
        return []
    inner = completion[1:].split("]", 1)[0]
    return inner.split(",") if inner else []


def true_steps(problem: str) -> list[str]:
    """The correct scratchpad steps of an addition ``problem`` such as ``"47+51="``.

    Parameters
    ----------
    problem
        Two non-negative integers, ``"a+b"`` or ``"a+b="``; the shorter one is zero-padded.

    Returns
    -------
    list of str
        One step ``"u+v+c=s"`` per column, units first, where ``c`` is the carry in.

    Raises
    ------
    ValueError
        ``problem`` is not an addition of two integers.

    Examples
    --------
    >>> true_steps("47+51=")
    ['7+1+0=8', '4+5+0=9']
    """
    match = re.fullmatch(r"(\d+)\+(\d+)=?", problem.strip())
    if match is None:
        raise ValueError(f"problem must look like 'a+b=', not {problem!r}")
    x, y = match[1][::-1], match[2][::-1]
    width = max(len(x), len(y))
    x, y = x.ljust(width, "0"), y.ljust(width, "0")
    steps, carry = [], 0
    for u, v in zip(x, y, strict=True):
        s = int(u) + int(v) + carry
        steps.append(f"{u}+{v}+{carry}={s}")
        carry = s // 10
    return steps


def step_is_valid(step: str) -> bool:
    """Whether a step ``"u+v+c=s"`` is internally consistent (``u + v + c == s``).

    Parameters
    ----------
    step
        One scratchpad step. Its digits are not compared with any problem.

    Returns
    -------
    bool
        ``False`` also when ``step`` does not have this form.

    Examples
    --------
    >>> step_is_valid("7+5+1=13"), step_is_valid("7+5+1=12")
    (True, False)
    """
    match = _STEP.fullmatch(step)
    return match is not None and int(match[1]) + int(match[2]) + int(match[3]) == int(match[4])
