"""The fixed addition world: prompts, the pretraining corpus, demonstrations and SFT.

Every stage of :mod:`generativeaikit.alignment` works on three-digit addition written in
``generativeaikit.datasets.ARITHMETIC_CHARS``. A prompt is ``"007+045="``; a response
is a direct answer ``"52."`` or a scratchpad ``"[7+5+0=12,0+4+1=5]52."`` (the format of
``generativeaikit.datasets.arithmetic``). A *hint* ``"0052="`` in front of the prompt carries
privileged information, the reference answer, for self-distillation.

The base model is "pretrained" on a web-like mixture: mostly direct answers, a third of
them wrong by a small slip, and some careful scratchpads. Supervised fine-tuning then
imitates clean demonstrations (Ouyang et al. 2022).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.alignment.core.base import AdditionPrompts, SequenceData
from generativeaikit.alignment.utils.checkpoints import CHECKPOINTS, checkpoint_state
from generativeaikit.alignment.utils.text import VOCAB, encode

BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]

__all__ = [
    "ALIGNMENT_GPT",
    "addition_corpus",
    "addition_prompts",
    "demonstrations",
    "load_policy",
    "masked_lm_loss",
    "pretrain",
    "scratchpad_text",
    "slip",
]

ALIGNMENT_GPT = nn.GPTConfig(vocab=VOCAB, d_model=32, n_layers=2, n_heads=4, context=48)
"""GPTConfig: The policy of every addition example, 27,552 parameters."""

_SLIPS = np.array([-10, -1, 1, 10])


def _operands(n: int, digits: int, seed: int) -> tuple[IntArray, IntArray]:
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, not {n!r}")
    if digits not in (1, 2, 3):
        raise ValueError(f"digits must be 1, 2 or 3, not {digits!r}")
    rng = np.random.default_rng(seed)
    hi = 10**digits
    return rng.integers(0, hi, n), rng.integers(0, hi, n)


def _problem(a: int, b: int, digits: int) -> str:
    return f"{a:0{digits}d}+{b:0{digits}d}="


def _hint(c: int, digits: int) -> str:
    return f"{c:0{digits + 1}d}="


def scratchpad_text(a: int, b: int) -> str:
    """The column-addition scratchpad of ``generativeaikit.datasets.arithmetic`` for ``a + b``.

    Parameters
    ----------
    a, b
        The operands, non-negative integers.

    Returns
    -------
    str
        One ``digit+digit+carry=sum`` step per column, units first, then the answer and
        ``"."``.

    Examples
    --------
    >>> scratchpad_text(85, 26)
    '[5+6+0=11,8+2+1=11]111.'
    """
    steps, carry = [], 0
    x, y = str(a)[::-1], str(b)[::-1]
    for i in range(max(len(x), len(y))):
        da = int(x[i]) if i < len(x) else 0
        db = int(y[i]) if i < len(y) else 0
        s = da + db + carry
        steps.append(f"{da}+{db}+{carry}={s}")
        carry = s // 10
    return "[" + ",".join(steps) + f"]{a + b}."


def slip(c: IntArray, rng: np.random.Generator) -> IntArray:
    """``c`` moved by a random slip of ``±1`` or ``±10``, kept non-negative.

    Parameters
    ----------
    c
        Non-negative integers, any shape.
    rng
        Source of the slips.

    Returns
    -------
    numpy.ndarray
        The moved values, same shape as ``c`` and never equal to it. A slip below zero goes up
        instead.

    Examples
    --------
    >>> import numpy as np
    >>> out = slip(np.array([5, 50]), np.random.default_rng(0))
    >>> bool(np.all(np.isin(np.abs(out - [5, 50]), [1, 10])))
    True
    """
    out: IntArray = np.asarray(c) + rng.choice(_SLIPS, size=np.shape(c))
    neg = out < 0
    out[neg] = np.asarray(c)[neg] + np.abs(out[neg] - np.asarray(c)[neg])
    return out


def addition_prompts(n: int, digits: int = 3, hint: bool = False, seed: int = 0) -> AdditionPrompts:
    """``n`` random prompts ``"007+045="`` (with a hint ``"0052="`` in front if ``hint``).

    Parameters
    ----------
    n
        Number of prompts.
    digits
        Digits of each operand (1, 2 or 3), zero-padded.
    hint
        Put the correct sum in front of ``tokens``; ``problems`` never shows it.
    seed
        Seed of the operands.

    Returns
    -------
    generativeaikit.alignment.core.base.AdditionPrompts
        The operands, sums, prompt texts and token ids.

    Raises
    ------
    ValueError
        ``n`` is not positive, or ``digits`` is not 1, 2 or 3.

    Examples
    --------
    >>> p = addition_prompts(2, seed=0)
    >>> p.problems, p.tokens.shape
    (('850+511=', '636+269='), (2, 8))
    >>> addition_prompts(1, hint=True, seed=0).tokens.shape
    (1, 13)
    """
    a, b = _operands(n, digits, seed)
    c = a + b
    problems = tuple(_problem(int(x), int(y), digits) for x, y in zip(a, b, strict=True))
    shown = [(_hint(int(s), digits) if hint else "") + p for s, p in zip(c, problems, strict=True)]
    return AdditionPrompts(a, b, c, problems, encode(shown))


def _rows(prompts: list[str], responses: list[str], width: int) -> SequenceData:
    tokens = encode([p + r for p, r in zip(prompts, responses, strict=True)], width)
    mask = np.zeros(tokens.shape, dtype=bool)
    for i, (p, r) in enumerate(zip(prompts, responses, strict=True)):
        mask[i, len(p) : len(p) + len(r)] = True
    texts = tuple(p + r for p, r in zip(prompts, responses, strict=True))
    return SequenceData(tokens, mask, texts)


def addition_corpus(
    n: int,
    digits: int = 3,
    scratchpad: float = 0.25,
    noise: float = 0.3,
    hints: float = 0.25,
    seed: int = 0,
    width: int = ALIGNMENT_GPT.context,
) -> SequenceData:
    """The base model's pretraining mixture.

    Parameters
    ----------
    n, digits
        Rows and operand digits.
    scratchpad
        Fraction of responses written as a scratchpad (always correct).
    noise
        Fraction of the *direct* answers that carry a slip (:func:`slip`).
    hints
        Fraction of rows that start with a correct hint, so the model learns to use one.
    seed
        Seed of the operands and the mixture.
    width
        Row length; rows are right-padded with ``"."``.

    Returns
    -------
    generativeaikit.alignment.core.base.SequenceData
        ``n`` rows of length ``width``, masked over the responses.

    Raises
    ------
    ValueError
        A fraction outside ``[0, 1]``, ``n`` not positive, ``digits`` not 1, 2 or 3, or a row
        longer than ``width``.

    Examples
    --------
    >>> data = addition_corpus(4, seed=0)
    >>> data.tokens.shape, data.mask.dtype
    ((4, 48), dtype('bool'))
    """
    for value, name in [(scratchpad, "scratchpad"), (noise, "noise"), (hints, "hints")]:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must lie in [0, 1], not {value!r}")
    a, b = _operands(n, digits, seed)
    rng = np.random.default_rng(seed + 1)
    c = a + b
    pad = rng.random(n) < scratchpad
    wrong = (~pad) & (rng.random(n) < noise)
    hinted = rng.random(n) < hints
    said = np.where(wrong, slip(c, rng), c)
    prompts, responses = [], []
    for i in range(n):
        x, y = int(a[i]), int(b[i])
        prompts.append((_hint(x + y, digits) if hinted[i] else "") + _problem(x, y, digits))
        responses.append(scratchpad_text(x, y) if pad[i] else f"{int(said[i])}.")
    return _rows(prompts, responses, width)


def demonstrations(
    prompts: AdditionPrompts, style: str = "direct", width: int = ALIGNMENT_GPT.context
) -> SequenceData:
    """Correct responses to ``prompts``: the labellers' demonstrations for SFT.

    Parameters
    ----------
    prompts
        From :func:`addition_prompts` (without hints).
    style
        ``"direct"`` (``"52."``), ``"scratchpad"``, or ``"mixed"`` (scratchpads on the
        even rows, as labellers who differ in how much work they show).
    width
        Row length; rows are right-padded with ``"."``.

    Returns
    -------
    generativeaikit.alignment.core.base.SequenceData
        One row per prompt, masked over the response.

    Raises
    ------
    ValueError
        An unknown ``style``, or a row longer than ``width``.

    Examples
    --------
    >>> demonstrations(addition_prompts(1, seed=0)).texts
    ('850+636=1486.',)
    """
    if style not in ("direct", "scratchpad", "mixed"):
        raise ValueError(f'style must be "direct", "scratchpad" or "mixed", not {style!r}')
    responses = [
        scratchpad_text(int(x), int(y))
        if style == "scratchpad" or (style == "mixed" and i % 2 == 0)
        else f"{int(x + y)}."
        for i, (x, y) in enumerate(zip(prompts.a, prompts.b, strict=True))
    ]
    return _rows(list(prompts.problems), responses, width)


def masked_lm_loss(model: nn.TinyGPT, tokens: IntArray, mask: npt.ArrayLike) -> nn.Tensor:
    """Mean next-token cross-entropy over the positions where ``mask`` is true.

    The prediction at position ``t`` is scored against token ``t + 1`` when
    ``mask[t + 1]`` holds, so prompts and padding cost nothing.

    Parameters
    ----------
    model
        The language model.
    tokens
        ``(B, T)`` ids.
    mask
        ``(B, T)``, true on the tokens to predict; column 0 is ignored.

    Returns
    -------
    generativeaikit.neural.Tensor
        Scalar loss in nats per token.

    Raises
    ------
    ValueError
        ``mask`` selects no target.
    """
    tokens = np.asarray(tokens)
    m = np.asarray(mask, dtype=bool)[:, 1:]
    if not m.any():
        raise ValueError("mask selects no target token")
    targets = np.where(m, tokens[:, 1:], -1)
    logits = model(tokens[:, :-1])
    return nn.cross_entropy(logits.reshape(-1, model.config.vocab), targets.reshape(-1), -1)


def pretrain(
    model: nn.TinyGPT,
    data: SequenceData,
    steps: int,
    batch: int = 64,
    lr: float = 3e-3,
    seed: int = 0,
) -> nn.TrainResult:
    """Fit ``model`` to the masked responses of ``data`` with AdamW (also used for SFT).

    Rows are trimmed to the longest one in each batch, so short answers train fast.

    Parameters
    ----------
    model
        Updated in place.
    data
        Rows from :func:`addition_corpus`, :func:`demonstrations` or
        :func:`~generativeaikit.alignment.instruction_data`.
    steps, batch
        Training steps and rows per step.
    lr
        Peak learning rate; it warms up over a tenth of the steps (at most 100), then follows
        a cosine to 0.
    seed
        Seed of the minibatches.

    Returns
    -------
    generativeaikit.neural.TrainResult
        The loss, learning rate and gradient norm of every step.
    """
    rows = len(data.texts)
    last = np.array([int(np.flatnonzero(r)[-1]) + 1 for r in data.mask])

    def draw(rng: np.random.Generator) -> tuple[IntArray, BoolArray]:
        idx = rng.integers(0, rows, batch)
        T = int(last[idx].max())
        return data.tokens[idx, :T], data.mask[idx, :T]

    def loss(m: nn.Module, b: tuple[IntArray, BoolArray]) -> nn.Tensor:
        assert isinstance(m, nn.TinyGPT)
        return masked_lm_loss(m, b[0], b[1])

    opt = nn.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    warm = min(100, steps // 10)

    def sched(step: int) -> float:
        return nn.cosine(step, lr, steps, warmup=warm)

    return nn.train(model, draw, loss, opt, steps, seed=seed, schedule=sched, clip=1.0)


def load_policy(stage: str = "sft") -> nn.TinyGPT:
    """The bundled ``"base"`` or ``"sft"`` policy (``scripts/checkpoints/alignment.py``).

    Parameters
    ----------
    stage
        ``"base"`` (pretrained on :func:`addition_corpus`) or ``"sft"`` (then fine-tuned on
        :func:`demonstrations`).

    Returns
    -------
    generativeaikit.neural.TinyGPT
        A new model with the configuration :data:`ALIGNMENT_GPT`.

    Raises
    ------
    ValueError
        An unknown ``stage``.

    Examples
    --------
    >>> load_policy("base").num_parameters()
    27552
    """
    if stage not in CHECKPOINTS[:2]:
        raise ValueError(f'stage must be "base" or "sft", not {stage!r}')
    model = nn.TinyGPT.from_config(ALIGNMENT_GPT, seed=0)
    model.load_state_dict(checkpoint_state(stage))
    return model
