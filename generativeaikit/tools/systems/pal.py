"""Program-aided language models: the model writes the steps, an interpreter does the sums.

A chain of thought asks a language model both to decompose a problem and to compute each
step, and one arithmetic slip spoils the answer. PAL keeps the first job for the model and
gives the second to a program.

Here the program writer is scripted: :func:`write_program` reads the numbers out of the
problem text. The arithmetic of the chain of thought is done by a real, tiny trained
language model (:func:`train_arithmetic`), whose mistakes are its own. Programs are never
executed as Python: :func:`run_program` parses assignments and passes each expression to
:class:`~generativeaikit.tools.Calculator`.

References
----------
L. Gao et al., "PAL: program-aided language models", *ICML*, PMLR 202, 10764-10799, 2023.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.tools.core.base import IntArray, WordProblem
from generativeaikit.tools.systems.environments import Calculator
from generativeaikit.tools.systems.retrieval_lm import train_masked_lm
from generativeaikit.tools.systems.toolformer import (
    TOOL_CHARS,
    encode_lines,
    generate_with_tool,
)
from generativeaikit.tools.utils import as_rng

__all__ = [
    "mental_arithmetic",
    "run_program",
    "train_arithmetic",
    "word_problems",
    "write_program",
]

_CONTEXT = 16
_ASSIGN = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*(.+?)\s*$")
_NAME = re.compile(r"[A-Za-z_]\w*")
_VERBS = ("finds", "buys", "wins", "is given")


def word_problems(
    n: int, steps: int = 3, scale: int = 1, seed: int | np.random.Generator = 0
) -> list[WordProblem]:
    """Addition word problems of ``steps`` steps.

    The starting amount is between 10 and 17 and each step adds 1 to 9, so that up to 8
    steps stay within two digits; ``scale`` multiplies every number.

    Parameters
    ----------
    n : int
        Number of problems, at least 1.
    steps : int, default 3
        Additions per problem, between 1 and 8.
    scale : int, default 1
        Factor on every number, to make the same problems harder to compute.
    seed : int or numpy.random.Generator, default 0
        Seed of the numbers and the wording. ``scale`` does not change the draws.

    Returns
    -------
    list of WordProblem
        The problems with their answers.

    Examples
    --------
    >>> p = word_problems(1, steps=2)[0]
    >>> p.text
    'Ada has 16 marbles. Ada wins 6 more. Ada buys 3 more. How many marbles does Ada have?'
    >>> p.numbers, p.answer
    ((16, 6, 3), 25)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(steps, "steps", minimum=1)
    _validation.integer(scale, "scale", minimum=1)
    if steps > 8:
        raise ValueError("steps must be at most 8")
    rng = as_rng(seed)
    out = []
    for _ in range(n):
        numbers = [scale * int(rng.integers(10, 18))]
        text = f"Ada has {numbers[0]} marbles."
        for _ in range(steps):
            numbers.append(scale * int(rng.integers(1, 10)))
            text += f" Ada {_VERBS[int(rng.integers(len(_VERBS)))]} {numbers[-1]} more."
        text += " How many marbles does Ada have?"
        out.append(WordProblem(text, tuple(numbers), sum(numbers)))
    return out


def write_program(text: str) -> str:
    """The program a language model would write for a :func:`word_problems` text.

    A scripted stand-in: every number in the text becomes one line.

    Parameters
    ----------
    text : str
        The problem, with at least one number.

    Returns
    -------
    str
        Assignments, one per line; the last one sets ``answer``.

    Examples
    --------
    >>> print(write_program("Ada has 12 marbles. Ada finds 5 more."))
    marbles = 12
    marbles = marbles + 5
    answer = marbles
    """
    numbers = re.findall(r"\d+", text)
    if not numbers:
        raise ValueError("text holds no number")
    lines = [f"marbles = {numbers[0]}", *(f"marbles = marbles + {k}" for k in numbers[1:])]
    return "\n".join([*lines, "answer = marbles"])


def run_program(program: str) -> str:
    """Interpret a program of assignments and return the value of ``answer``.

    Each line is ``name = expression``. Known names are replaced by their values and the
    expression goes to :class:`~generativeaikit.tools.Calculator`. Mistakes come back as an
    ``error`` observation, as from any other tool.

    Parameters
    ----------
    program : str
        The program; blank lines are ignored.

    Returns
    -------
    str
        The value of ``answer``, or a text that starts with ``error``.

    Examples
    --------
    >>> run_program("x = 3 * 4\\nanswer = x + 1")
    '13'
    >>> run_program("answer = y + 1"), run_program("import os")
    ('error: unknown name y', 'error: expected name = expression')
    """
    calc = Calculator()
    values: dict[str, str] = {}
    for line in filter(str.strip, program.splitlines()):
        m = _ASSIGN.match(line)
        if m is None:
            return "error: expected name = expression"
        name, expr = m.groups()
        unknown = [v for v in _NAME.findall(expr) if v not in values]
        if unknown:
            return f"error: unknown name {unknown[0]}"
        result = calc(_NAME.sub(lambda v: f"({values[v.group()]})", expr))
        if result.startswith("error"):
            return result
        values[name] = result
    return values.get("answer", "error: no answer")


def train_arithmetic(n_lines: int = 700, steps: int = 1000, seed: int = 0) -> neural.TinyGPT:
    """A character language model trained on sums such as ``47+6=53.``.

    The first operand is between 10 and 89 and the second between 1 and 9. With the
    defaults, training takes about 9 seconds on an M4 and leaves some sums unseen.

    Parameters
    ----------
    n_lines : int, default 700
        Training lines, drawn with replacement from the 720 possible sums.
    steps : int, default 1000
        Optimisation steps of 64 lines.
    seed : int, default 0
        Seed of the lines, the initial weights and the batches.

    Returns
    -------
    TinyGPT
        The trained model, over ``TOOL_CHARS``.

    Examples
    --------
    >>> train_arithmetic(20, steps=1).num_parameters() < 30_000
    True
    """
    _validation.integer(n_lines, "n_lines", minimum=1)
    rng = as_rng(seed)
    a: IntArray = rng.integers(10, 90, n_lines)
    b: IntArray = rng.integers(1, 10, n_lines)
    lines = [f"{x}+{y}={x + y}." for x, y in zip(a.tolist(), b.tolist(), strict=True)]
    x, y = encode_lines(lines, _CONTEXT)
    return train_masked_lm(
        x, y, len(TOOL_CHARS), steps, d_model=32, n_layers=2, n_heads=4, batch=64, seed=seed
    )


def mental_arithmetic(
    model: Callable[[IntArray], neural.Tensor], problem: WordProblem
) -> tuple[str, ...]:
    """Work through ``problem`` with the language model doing every sum.

    The decomposition is given, as in :func:`write_program`; the model completes
    ``total+amount=`` at each step and its result, right or wrong, starts the next one.

    Parameters
    ----------
    model : callable
        A language model over ``TOOL_CHARS``, such as that of
        :func:`train_arithmetic`.
    problem : WordProblem
        The problem.

    Returns
    -------
    tuple of str
        The model's running totals, the last of which is its answer. The chain stops early
        with ``"?"`` when the model does not write a number.

    Examples
    --------
    >>> mental_arithmetic(train_arithmetic(20, steps=1), word_problems(1)[0])[-1]
    '?'
    """
    total = str(problem.numbers[0])
    totals: list[str] = []
    for amount in problem.numbers[1:]:
        prompt = f"{total}+{amount}="
        out = generate_with_tool(model, [prompt], use_tool=False, max_length=_CONTEXT)[0]
        total = out[len(prompt) :].rstrip(".")
        if not total.isdigit():
            return (*totals, "?")
        totals.append(total)
    return tuple(totals)
