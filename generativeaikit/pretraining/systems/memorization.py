"""Duplicated training data, verbatim memorization and exact-substring deduplication."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.pretraining.core.base import DedupResult, ExtractionResult, IntArray

__all__ = ["dedup_exact", "extraction", "greedy_continue", "insert_copies"]


def insert_copies(text: str, passage: str, copies: int, seed: int = DEFAULT_SEED) -> str:
    """Insert ``copies`` copies of ``passage`` at random line breaks of ``text``.

    Examples
    --------
    >>> t = generativeaikit.pretraining.insert_copies("a\\nb\\nc\\n", "XY\\n", 2, seed=0)
    >>> t.count("XY"), len(t)
    (2, 12)
    """
    _validation.integer(copies, "copies")
    _validation.seed(seed)
    lines = text.splitlines(keepends=True)
    if not lines:
        raise ValueError("text must have at least one line")
    slots = np.sort(np.random.default_rng(seed).integers(0, len(lines) + 1, size=copies))
    out, previous = [], 0
    for slot in slots:
        out += [*lines[previous:slot], passage]
        previous = int(slot)
    return "".join(out + lines[previous:])


def greedy_continue(model: nn.Module, prompts: IntArray, steps: int, context: int) -> IntArray:
    """Greedy (argmax) continuations ``(n, steps)`` of each prompt row, keeping at most
    the last ``context`` tokens as input.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> m = pt.TinyTransformer(5, 8, 1, 2, 6, seed=0)
    >>> pt.greedy_continue(m, np.zeros((3, 4), dtype=int), 5, 6).shape
    (3, 5)
    """
    _validation.array(prompts, "prompts", ndim=2, kind="iu")
    _validation.integer(steps, "steps", minimum=1)
    _validation.integer(context, "context", minimum=1)
    seq = np.asarray(prompts)
    with nn.no_grad():
        for _ in range(steps):
            logits = model(seq[:, -context:]).data[:, -1]
            seq = np.concatenate([seq, logits.argmax(-1)[:, None]], axis=1)
    return seq[:, prompts.shape[1] :]


def extraction(
    model: nn.Module, prompts: IntArray, continuations: IntArray, context: int
) -> ExtractionResult:
    """How much of each true continuation greedy decoding reproduces.

    ``matched[i]`` is the fraction of positions of row ``i`` that agree; ``exact[i]``
    is whether all of them do (Carlini et al.'s *extractable* with a known prefix).

    References
    ----------
    N. Carlini et al., "Quantifying memorization across neural language models",
    *ICLR*, 2023, sec. 3.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> m = pt.TinyTransformer(5, 8, 1, 2, 6, seed=0)
    >>> out = pt.extraction(m, np.zeros((2, 3), dtype=int), np.zeros((2, 2), dtype=int), 6)
    >>> out.matched.shape, out.exact.dtype
    ((2,), dtype('bool'))
    """
    _validation.array(continuations, "continuations", ndim=2, kind="iu")
    if continuations.shape[0] != prompts.shape[0]:
        raise ValueError("prompts and continuations need the same number of rows")
    guess = greedy_continue(model, prompts, continuations.shape[1], context)
    same = guess == continuations
    return ExtractionResult(same.mean(axis=1), same.all(axis=1))


def dedup_exact(text: str, min_length: int = 50) -> DedupResult:
    """Remove repeats of any substring of at least ``min_length`` characters.

    A scan over ``min_length``-character windows, hashed into a set: every character
    covered by a window that already occurred earlier is dropped, so the first copy of
    a repeated passage stays and later copies vanish. Lee et al.'s ExactSubstr applies
    the same rule to 50-token windows with a suffix array.

    References
    ----------
    K. Lee et al., "Deduplicating training data makes language models better", *ACL*,
    2022, sec. 3.

    Examples
    --------
    >>> out = generativeaikit.pretraining.dedup_exact("abcdef--abcdef", 4)
    >>> out.text, out.removed, out.spans.tolist()
    ('abcdef--', 6, [[8, 14]])
    """
    _validation.integer(min_length, "min_length", minimum=1)
    seen: set[str] = set()
    cover = np.zeros(len(text) + 1, int)
    for i in range(len(text) - min_length + 1):
        window = text[i : i + min_length]
        if window in seen:
            cover[i] += 1
            cover[i + min_length] -= 1
        else:
            seen.add(window)
    drop = np.cumsum(cover)[: len(text)] > 0
    kept = "".join(c for c, d in zip(text, drop, strict=True) if not d)
    edges = np.diff(np.concatenate([[0], drop.astype(int), [0]]))
    spans = np.stack([np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)], axis=1)
    return DedupResult(kept, int(drop.sum()), min_length, spans.reshape(-1, 2))
