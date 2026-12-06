"""Arithmetic: modular addition for grokking, multi-digit problems, and a reward oracle.

:func:`verify` is the checkable reward that ``alignment`` (RLVR) and
``reasoning`` (self-consistency, verifiers) use: it parses a model's answer and
compares it with the exact result of the problem.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation

__all__ = [
    "ARITHMETIC_CHARS",
    "ArithmeticProblems",
    "ModularAddition",
    "arithmetic",
    "modular_addition",
    "verify",
]

IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

ARITHMETIC_CHARS = "0123456789+*=[],."
"""str: Character vocabulary of :func:`arithmetic`; character ``i`` has id ``i``."""

_MAX_DIGITS = 9  # products of two 9-digit numbers still fit in int64
_PROBLEM = re.compile(r"(\d+)([+*])(\d+)=?")


@dataclass(frozen=True)
class ModularAddition:
    """Every pair ``(a, b)`` of residues mod ``p`` with target ``(a + b) mod p``.

    Attributes
    ----------
    p
        The modulus.
    tokens
        ``(p * p, 3)`` rows ``[a, b, =]``, where ``=`` has id ``p``.
    targets
        ``(p * p,)`` values ``(a + b) mod p``.
    train, val
        Disjoint row indices that together cover every pair.
    """

    p: int
    tokens: IntArray
    targets: IntArray
    train: IntArray
    val: IntArray

    @property
    def vocab_size(self) -> int:
        """int: ``p`` residues plus the ``=`` token."""
        return self.p + 1


def modular_addition(p: int, train_fraction: float = 0.3, seed: int = 0) -> ModularAddition:
    """Return the full modular-addition table with a random train/val split.

    Grokking appears when a small model with weight decay is trained on a
    fraction of the table: validation accuracy jumps long after training
    accuracy reaches 100%.

    Parameters
    ----------
    p
        The modulus, at least 2 (a prime such as 97 in the original paper).
    train_fraction
        Share of the ``p * p`` pairs in ``train``, rounded to the nearest pair.
    seed
        Seed of the split.

    Returns
    -------
    ModularAddition
        The table and the split.

    Raises
    ------
    ValueError
        ``p`` is below 2 or ``train_fraction`` is outside [0, 1].

    References
    ----------
    Power, A. et al. (2022). Grokking: generalization beyond overfitting on
    small algorithmic datasets. arXiv:2201.02177.

    Examples
    --------
    >>> m = modular_addition(5, 0.5, seed=0)
    >>> m.tokens[7].tolist(), int(m.targets[7])
    ([1, 2, 5], 3)
    """
    _validation.integer(p, "p", 2)
    _validation.probability(train_fraction, "train_fraction")
    _validation.seed(seed)
    a, b = np.divmod(np.arange(p * p, dtype=np.int64), p)
    tokens = np.stack([a, b, np.full_like(a, p)], axis=1)
    order = np.random.default_rng(seed).permutation(p * p)
    cut = round(train_fraction * p * p)
    return ModularAddition(
        p=p,
        tokens=tokens,
        targets=(a + b) % p,
        train=np.sort(order[:cut]),
        val=np.sort(order[cut:]),
    )


@dataclass(frozen=True)
class ArithmeticProblems:
    """Multi-digit problems as strings and as character-id sequences.

    Attributes
    ----------
    a, b, c
        ``(n,)`` operands and exact results.
    problems
        Prompts such as ``"123+45="``.
    answers
        Completions such as ``"168."``, optionally preceded by a ``[...]`` scratchpad.
    tokens
        ``(n, T)`` ids of ``problem + answer`` in :data:`ARITHMETIC_CHARS`, padded with ``"."``.
    mask
        ``(n, T)`` booleans, ``True`` over the answer characters.
    vocab
        The characters of :data:`ARITHMETIC_CHARS`.
    """

    a: IntArray
    b: IntArray
    c: IntArray
    problems: tuple[str, ...]
    answers: tuple[str, ...]
    tokens: IntArray
    mask: BoolArray
    vocab: tuple[str, ...]


def _digits(x: int) -> list[int]:
    """Decimal digits of ``x``, least significant first."""
    return [int(ch) for ch in reversed(str(x))]


def _scratchpad(x: int, y: int, op: str) -> str:
    if op == "+":
        dx, dy = _digits(x), _digits(y)
        width = max(len(dx), len(dy))
        dx, dy = dx + [0] * (width - len(dx)), dy + [0] * (width - len(dy))
        steps, carry = [], 0
        for u, v in zip(dx, dy, strict=True):
            steps.append(f"{u}+{v}+{carry}={u + v + carry}")
            carry = (u + v + carry) // 10
    else:
        steps = [f"{x}*{d * 10**i}={x * d * 10**i}" for i, d in enumerate(_digits(y))]
    return "[" + ",".join(steps) + "]"


def arithmetic(
    n: int,
    digits: int,
    op: Literal["+", "*"] = "+",
    scratchpad: bool = False,
    seed: int = 0,
) -> ArithmeticProblems:
    """Sample multi-digit addition or multiplication problems.

    Operands are uniform in ``[0, 10**digits)``. With ``scratchpad=True`` the
    answer first lists the intermediate steps: for addition one
    ``digit+digit+carry=sum`` step per column from the right; for
    multiplication one shifted partial product per digit of ``b``.

    Parameters
    ----------
    n
        Number of problems.
    digits
        Maximum operand length, 1 to 9.
    op
        ``"+"`` or ``"*"``.
    scratchpad
        Prefix each answer with its worked steps.
    seed
        Random seed.

    Returns
    -------
    ArithmeticProblems
        Strings, operands, results and character ids.

    Raises
    ------
    ValueError
        Unknown ``op`` or ``digits`` outside 1..9.

    References
    ----------
    Nye, M. et al. (2021). Show your work: scratchpads for intermediate
    computation with language models. arXiv:2112.00114.

    Examples
    --------
    >>> p = arithmetic(1, digits=2, scratchpad=True, seed=1)
    >>> p.problems[0] + p.answers[0]
    '47+51=[7+1+0=8,4+5+0=9]98.'
    """
    if op not in ("+", "*"):
        raise ValueError(f"op must be '+' or '*', not {op!r}")
    _validation.integer(n, "n", 1)
    _validation.integer(digits, "digits", 1)
    _validation.seed(seed)
    if digits > _MAX_DIGITS:
        raise ValueError(f"digits must be at most {_MAX_DIGITS}")
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, 10**digits, size=(2, n), dtype=np.int64)
    c = a + b if op == "+" else a * b
    problems = tuple(f"{x}{op}{y}=" for x, y in zip(a.tolist(), b.tolist(), strict=True))
    answers = tuple(
        (_scratchpad(x, y, op) if scratchpad else "") + f"{z}."
        for x, y, z in zip(a.tolist(), b.tolist(), c.tolist(), strict=True)
    )
    width = max(len(q) + len(r) for q, r in zip(problems, answers, strict=True))
    ids = {ch: i for i, ch in enumerate(ARITHMETIC_CHARS)}
    tokens = np.full((n, width), ids["."], dtype=np.int64)
    mask = np.zeros((n, width), dtype=bool)
    for i, (q, r) in enumerate(zip(problems, answers, strict=True)):
        tokens[i, : len(q) + len(r)] = [ids[ch] for ch in q + r]
        mask[i, len(q) : len(q) + len(r)] = True
    return ArithmeticProblems(
        a=a,
        b=b,
        c=c,
        problems=problems,
        answers=answers,
        tokens=tokens,
        mask=mask,
        vocab=tuple(ARITHMETIC_CHARS),
    )


def verify(answer: str, problem: str) -> bool:
    """Return whether ``answer`` states the exact result of ``problem``.

    The final answer is the text after the last ``"]"`` (so a scratchpad is
    ignored), stripped of whitespace and of one trailing ``"."``. It must be a
    plain non-negative integer; anything else is wrong, never an error.

    Parameters
    ----------
    answer
        A model's completion.
    problem
        ``"a+b="`` or ``"a*b="`` (the ``"="`` is optional).

    Returns
    -------
    bool
        ``True`` exactly when the stated result is correct.

    Raises
    ------
    ValueError
        ``problem`` is not of that form.

    References
    ----------
    Lambert, N. et al. (2024). Tülu 3: pushing frontiers in open language model
    post-training (reinforcement learning with verifiable rewards).
    arXiv:2411.15124.

    Examples
    --------
    >>> verify("[3+4+0=7]7.", "3+4=")
    True
    >>> verify("8", "3+4=")
    False
    """
    match = _PROBLEM.fullmatch(problem.strip())
    if match is None:
        raise ValueError(f"problem must look like 'a+b=' or 'a*b=', not {problem!r}")
    x, op, y = int(match[1]), match[2], int(match[3])
    final = answer.rsplit("]", 1)[-1].strip()
    final = final[:-1] if final.endswith(".") else final
    if not (final.isascii() and final.isdigit()):
        return False
    return int(final) == (x + y if op == "+" else x * y)
