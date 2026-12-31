"""Toolformer: a language model that teaches itself when a calculator call helps.

Texts are additions ``a+b=c.``. A call is written inline as ``[a+b>c]``: the argument, then
``>`` and the tool's result. Toolformer samples candidate calls, executes them, and keeps
a call only if it lowers the model's loss on the text that follows by at least ``tau``,

.. math::

    L^- - L^+ \\ge \\tau, \\qquad L^- = \\min(L(\\text{no call}), L(\\text{call, no result})),

with :math:`L` a weighted negative log-likelihood of the continuation. Fine-tuning on the
kept calls teaches the model to emit them; at inference, decoding pauses at ``>`` and the
simulated :class:`~generativeaikit.tools.Calculator` writes the result. Candidates sit only where
the argument is already written (from ``=`` on), as the paper samples calls conditioned
on the prefix; model output is parsed, never executed (scope rule D3).

References
----------
T. Schick, J. Dwivedi-Yu, R. Dessi, R. Raileanu, M. Lomeli, L. Zettlemoyer, N. Cancedda
and T. Scialom, "Toolformer: language models can teach themselves to use tools",
*NeurIPS*, 2023 (arXiv:2302.04761).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import numpy as np

from generativeaikit import _checkpoints, _validation, datasets, neural
from generativeaikit.tools.core.base import FloatArray, IntArray, ToolCallFilter
from generativeaikit.tools.systems.environments import Calculator
from generativeaikit.tools.utils import as_rng

__all__ = [
    "TOOL_CHARS",
    "addition_lines",
    "augment",
    "call_weights",
    "encode_lines",
    "filter_calls",
    "generate_with_tool",
    "insert_call",
    "strip_calls",
    "tool_tokenizer",
    "toolformer_base",
    "with_random_calls",
]

TOOL_CHARS = "+.0123456789=>[]"
"""Sorted characters of the addition texts and their inline calls."""

_CALL = re.compile(r"\[[^\]]*\]")


def tool_tokenizer() -> datasets.CharTokenizer:
    """The :class:`~generativeaikit.datasets.text.CharTokenizer` over :data:`TOOL_CHARS`.

    Returns
    -------
    CharTokenizer
        The tokenizer of :func:`toolformer_base`.
    """
    return datasets.CharTokenizer(TOOL_CHARS)


def toolformer_base() -> neural.TinyGPT:
    """The bundled base model of the Toolformer example, in eval mode.

    A :class:`~generativeaikit.neural.TinyGPT` (``d_model=32``, two layers, four heads, context 32)
    trained by :func:`~generativeaikit.tools.train_masked_lm` for 2000 steps on 4000
    :func:`addition_lines` of three digits, half of them with a random call
    (:func:`with_random_calls`); ``scripts/checkpoints/tools.py`` regenerates it. A
    checkpoint keeps the example's numbers the same on every machine: 2000 steps amplify
    the last-bit differences between BLAS kernels.

    Returns
    -------
    TinyGPT
        A new copy of the model on each call.

    Examples
    --------
    >>> model = toolformer_base()
    >>> model.num_parameters(), model.training
    (27008, False)
    """
    data = _checkpoints.load("tools_toolformer_base")
    model = neural.TinyGPT(len(TOOL_CHARS), 32, 2, 4, 32, seed=0)
    model.load_state_dict(
        {k: np.asarray(v, dtype=np.float64) for k, v in data.items() if not k.startswith("__")}
    )
    model.eval()
    return model


def addition_lines(n: int, digits: int = 3, seed: int | np.random.Generator = 0) -> list[str]:
    """``n`` texts ``a+b=c.`` with ``digits``-digit operands.

    Parameters
    ----------
    n : int
        Number of lines, at least 1.
    digits : int, default 3
        Digits of each operand, at least 1.
    seed : int or numpy.random.Generator, default 0
        Seed of the operands.

    Returns
    -------
    list of str
        The lines, each ending in a full stop.

    Examples
    --------
    >>> addition_lines(2, digits=2, seed=0)
    ['86+56=142.', '67+34=101.']
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(digits, "digits", minimum=1)
    rng = as_rng(seed)
    a, b = rng.integers(10 ** (digits - 1), 10**digits, size=(2, n))
    return [f"{x}+{y}={x + y}." for x, y in zip(a.tolist(), b.tolist(), strict=False)]


def insert_call(line: str, position: int, result: bool = True) -> str:
    """``line`` with the call ``[a+b>c]`` (or ``[a+b>]`` without its result) at ``position``.

    ``position`` must be at or after ``=``, where the argument is already written.

    Parameters
    ----------
    line : str
        A line from :func:`addition_lines`.
    position : int
        Character index to insert before, from the ``=`` to the last character.
    result : bool, default True
        Whether to write the tool's answer into the call.

    Returns
    -------
    str
        The line with its call.

    Examples
    --------
    >>> insert_call("12+30=42.", 5)
    '12+30[12+30>42]=42.'
    >>> insert_call("12+30=42.", 6, result=False)
    '12+30=[12+30>]42.'
    """
    expr = line[: line.index("=")]
    if not len(expr) <= position < len(line):
        raise ValueError(f"position must be in [{len(expr)}, {len(line) - 1}]")
    out = Calculator()(expr) if result else ""
    return f"{line[:position]}[{expr}>{out}]{line[position:]}"


def with_random_calls(
    lines: Sequence[str], fraction: float = 0.5, seed: int | np.random.Generator = 0
) -> list[str]:
    """A ``fraction`` of ``lines`` gets one call at a uniform valid position.

    This is the stand-in for the paper's few-shot prompt: the base model learns the call
    syntax and to copy a result, but not where a call pays off.

    Parameters
    ----------
    lines : sequence of str
        Lines from :func:`addition_lines`.
    fraction : float, default 0.5
        Probability that a line gets a call, in ``[0, 1]``.
    seed : int or numpy.random.Generator, default 0
        Seed of the choice of lines and positions.

    Returns
    -------
    list of str
        All the lines, in their original order.

    Examples
    --------
    >>> with_random_calls(["1+2=3.", "2+2=4."], fraction=1.0, seed=0)
    ['1+2=[1+2>3]3.', '2+2[2+2>4]=4.']
    """
    _validation.probability(fraction, "fraction")
    rng = as_rng(seed)
    out = []
    for s in lines:
        if rng.random() < fraction:
            s = insert_call(s, int(rng.integers(s.index("="), len(s))))
        out.append(s)
    return out


def encode_lines(lines: Sequence[str], context: int) -> tuple[IntArray, IntArray]:
    """Next-character ``(inputs, targets)`` rows of width ``context``; padding targets ``-1``.

    Parameters
    ----------
    lines : sequence of str
        Texts over :data:`TOOL_CHARS`, each of at most ``context + 1`` characters.
    context : int
        Width of the rows.

    Returns
    -------
    tuple of numpy.ndarray
        ``inputs`` and ``targets``, each of shape ``(len(lines), context)``.

    Examples
    --------
    >>> x, y = encode_lines(["1+2=3."], 8)
    >>> y[0].tolist()
    [0, 4, 12, 5, 1, -1, -1, -1]
    """
    tok = tool_tokenizer()
    pad = TOOL_CHARS.index(".")
    inputs = np.full((len(lines), context), pad, dtype=np.int64)
    targets = np.full((len(lines), context), -1, dtype=np.int64)
    for i, s in enumerate(lines):
        if len(s) > context + 1:
            raise ValueError(f"line {s!r} is longer than context + 1 = {context + 1}")
        ids = tok.encode(s)
        inputs[i, : len(ids) - 1] = ids[:-1]
        targets[i, : len(ids) - 1] = ids[1:]
    return inputs, targets


def call_weights(n: int, decay: float = 0.2) -> FloatArray:
    """Toolformer's loss weights ``max(0, 1 - decay * t)`` for the ``n`` tokens after a call.

    The paper uses ``decay = 0.2``: only the next five tokens count. ``decay = 0`` weights
    the whole continuation equally.

    Parameters
    ----------
    n : int
        Number of tokens, non-negative.
    decay : float, default 0.2
        Weight lost per token, non-negative.

    Returns
    -------
    ndarray
        Weights, shape ``(n,)``; they are not normalised.

    Examples
    --------
    >>> call_weights(6).tolist()
    [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]
    """
    _validation.integer(n, "n", minimum=0)
    if decay < 0:
        raise ValueError("decay must be non-negative")
    w: FloatArray = np.maximum(0.0, 1.0 - decay * np.arange(n))
    return np.round(w, 12)


def _line_logprobs(model: neural.TinyGPT, lines: Sequence[str]) -> list[FloatArray]:
    """``out[i][j] = log p(lines[i][j + 1] | lines[i][: j + 1])``."""
    x, y = encode_lines(lines, model.config.context)
    with neural.no_grad():
        logp = neural.log_softmax(model(x)).data
    picked = np.take_along_axis(logp, np.maximum(y, 0)[..., None], -1)[..., 0]
    return [picked[i, : len(s) - 1] for i, s in enumerate(lines)]


def _continuation_loss(logp: FloatArray, start: int, w: FloatArray) -> float:
    """Weighted NLL of ``len(w)`` tokens whose first sits at character ``start``."""
    return float(-(logp[start - 1 : start - 1 + len(w)] * w).sum())


def filter_calls(
    model: neural.TinyGPT, lines: Sequence[str], tau: float = 1.0, decay: float = 0.2
) -> ToolCallFilter:
    """Score a call at every valid position of every line and keep those with gain ``>= tau``.

    For a call ``c`` inserted before character ``p``, all three losses are over the same
    tokens ``line[p:]`` with weights :func:`call_weights`; ``L^+`` reads them after the
    call with its result, ``L^-`` takes the better of no call and the call without result.

    Parameters
    ----------
    model : TinyGPT
        The language model whose losses decide.
    lines : sequence of str
        Plain lines from :func:`addition_lines`.
    tau : float, default 1.0
        Smallest gain :math:`L^- - L^+` worth keeping, in nats.
    decay : float, default 0.2
        Decay of :func:`call_weights`.

    Returns
    -------
    ToolCallFilter
        Every candidate call with its line, position, gain and verdict.
    """
    example, position, gain = [], [], []
    for i, s in enumerate(lines):
        cands = list(range(s.index("="), len(s)))
        with_r = [insert_call(s, p) for p in cands]
        no_r = [insert_call(s, p, result=False) for p in cands]
        lp = _line_logprobs(model, [s, *with_r, *no_r])
        for k, p in enumerate(cands):
            w = call_weights(len(s) - p, decay)
            plain = _continuation_loss(lp[0], p, w)
            plus = _continuation_loss(lp[1 + k], p + len(with_r[k]) - len(s), w)
            minus = _continuation_loss(lp[1 + len(cands) + k], p + len(no_r[k]) - len(s), w)
            example.append(i)
            position.append(p)
            gain.append(min(plain, minus) - plus)
    g = np.array(gain)
    return ToolCallFilter(np.array(example), np.array(position), g, g >= tau)


def augment(lines: Sequence[str], filt: ToolCallFilter) -> list[str]:
    """Each line with its highest-gain kept call inserted; lines with none stay plain.

    Parameters
    ----------
    lines : sequence of str
        The lines that were filtered.
    filt : ToolCallFilter
        The output of :func:`filter_calls` for the same lines.

    Returns
    -------
    list of str
        The fine-tuning texts, one per line.

    Examples
    --------
    >>> f = ToolCallFilter(np.array([0, 0, 1]), np.array([3, 4, 3]),
    ...                    np.array([2.0, 3.0, 0.1]), np.array([True, True, False]))
    >>> augment(["1+2=3.", "2+2=4."], f)
    ['1+2=[1+2>3]3.', '2+2=4.']
    """
    out = list(lines)
    best: dict[int, tuple[float, int]] = {}
    for e, p, g, k in zip(filt.example, filt.position, filt.gain, filt.kept, strict=False):
        if k and g > best.get(int(e), (-np.inf, 0))[0]:
            best[int(e)] = (float(g), int(p))
    for e, (_, p) in best.items():
        out[e] = insert_call(lines[e], p)
    return out


def strip_calls(text: str) -> str:
    """``text`` without its inline ``[...]`` calls.

    Parameters
    ----------
    text : str
        A text that may hold calls.

    Returns
    -------
    str
        The text a reader should see.

    Examples
    --------
    >>> strip_calls("1+2[1+2>3]=3.")
    '1+2=3.'
    """
    return _CALL.sub("", text)


def generate_with_tool(
    model: Callable[[IntArray], neural.Tensor],
    prompts: Sequence[str],
    *,
    use_tool: bool = True,
    max_length: int = 32,
) -> list[str]:
    """Greedy decoding until ``.``; with ``use_tool``, each ``>`` triggers the calculator.

    The argument between the last ``[`` and ``>`` is parsed by :class:`Calculator`; its
    result and ``]`` are appended to the text. A malformed argument returns an ``error``
    observation, which is dropped, and decoding goes on. ``model`` maps ``(1, T)`` ids to
    ``(1, T, vocab)`` logits.

    Parameters
    ----------
    model : callable
        The language model, such as a :class:`~generativeaikit.neural.TinyGPT`.
    prompts : sequence of str
        Texts to continue, over :data:`TOOL_CHARS`.
    use_tool : bool, default True
        Whether to run the calculator; ``False`` leaves the model to write the result.
    max_length : int, default 32
        Longest text, in characters, prompt included.

    Returns
    -------
    list of str
        Each prompt with its continuation, calls included.
    """
    tok = tool_tokenizer()
    calc = Calculator()
    outs = []
    for s in prompts:
        while len(s) < max_length and not s.endswith("."):
            with neural.no_grad():
                logits = model(tok.encode(s)[None]).data
            c = TOOL_CHARS[int(logits[0, -1].argmax())]
            s += c
            if use_tool and c == ">" and "[" in s:
                result = calc(s[s.rindex("[") + 1 : -1])
                if not result.startswith("error"):
                    s += result + "]"
        outs.append(s)
    return outs
