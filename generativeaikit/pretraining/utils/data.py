"""Data helpers: the Shakespeare tokenizer, random windows and DoReMi's domains."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from generativeaikit import _validation, datasets
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.pretraining.core.base import IntArray

__all__ = ["DOMAINS", "domain_texts", "shakespeare_ids", "windows"]

DOMAINS = ("shakespeare", "dyck", "arithmetic", "copy")
"""The four domains of the DoReMi mixture, in order."""


@lru_cache(maxsize=1)
def _tokenizer() -> datasets.CharTokenizer:
    return datasets.CharTokenizer.from_text(
        datasets.shakespeare("train") + datasets.shakespeare("val")
    )


def shakespeare_ids(split: str = "train") -> tuple[datasets.CharTokenizer, IntArray]:
    """The 84-symbol Shakespeare tokenizer and the encoded ``split``.

    Parameters
    ----------
    split
        ``"train"`` or ``"val"``.

    Returns
    -------
    tuple
        The :class:`~generativeaikit.datasets.CharTokenizer`, the same for both splits, and
        the 1-D array of ids.

    Examples
    --------
    >>> from generativeaikit.pretraining.utils import shakespeare_ids
    >>> tok, ids = shakespeare_ids("val")
    >>> tok.vocab_size, tok.decode(ids[:4]) == generativeaikit.datasets.shakespeare("val")[:4]
    (84, True)
    """
    tok = _tokenizer()
    return tok, tok.encode(datasets.shakespeare(split))


def windows(ids: IntArray, length: int, n: int, rng: np.random.Generator) -> IntArray:
    """``n`` random contiguous windows of ``length`` tokens, shape ``(n, length)``.

    Parameters
    ----------
    ids
        1-D token ids.
    length
        Tokens per window.
    n
        Number of windows; they may overlap.
    rng
        Generator to draw from.

    Returns
    -------
    numpy.ndarray
        ``(n, length)`` token ids.

    Raises
    ------
    ValueError
        ``ids`` is shorter than ``length``.

    Examples
    --------
    >>> from generativeaikit.pretraining.utils import windows
    >>> windows(np.arange(10), 3, 2, np.random.default_rng(0)).tolist()
    [[6, 7, 8], [5, 6, 7]]
    """
    _validation.integer(length, "length", minimum=1)
    _validation.integer(n, "n", minimum=1)
    if len(ids) < length:
        raise ValueError(f"{len(ids)} tokens are fewer than a window of {length}")
    starts = rng.integers(0, len(ids) - length + 1, size=n)
    out: IntArray = np.asarray(ids)[starts[:, None] + np.arange(length)]
    return out


def domain_texts(n: int = 400, seed: int = DEFAULT_SEED) -> dict[str, str]:
    """One text per DoReMi domain, each roughly ``n`` short documents long.

    Shakespeare lines; balanced brackets (``generativeaikit.datasets.dyck``); addition
    problems with answers (``generativeaikit.datasets.arithmetic``); and ``x|x`` copy
    strings (``generativeaikit.datasets.sequence_task``). Documents end in a newline.

    Parameters
    ----------
    n
        Number of documents per domain. The Shakespeare text is instead one passage of ``40
        * n`` characters.
    seed
        Seed of the random draws.

    Returns
    -------
    dict of str to str
        The text of each domain, in the order of ``DOMAINS``.

    Examples
    --------
    >>> from generativeaikit.pretraining.utils import domain_texts
    >>> texts = domain_texts(2, seed=0)
    >>> list(texts), texts["arithmetic"].splitlines()[0]
    (['shakespeare', 'dyck', 'arithmetic', 'copy'], '850+511=1361.')
    """
    _validation.integer(n, "n", minimum=1)
    _validation.seed(seed)
    text = datasets.shakespeare("train")
    start = int(np.random.default_rng(seed).integers(0, len(text) - 40 * n))
    plays = text[start : start + 40 * n]
    dyck = datasets.dyck(n, 2, 16, seed)
    sums = datasets.arithmetic(n, 3, seed=seed)
    copy = datasets.sequence_task("copy", n, 6, 10, seed)

    def render(tokens: IntArray, vocab: tuple[str, ...]) -> str:
        return "".join("".join(vocab[t] for t in row) + "\n" for row in tokens)

    return {
        "shakespeare": plays,
        "dyck": render(dyck.tokens, dyck.vocab),
        "arithmetic": "".join(
            p + a + "\n" for p, a in zip(sums.problems, sums.answers, strict=True)
        ),
        "copy": render(copy.tokens, copy.vocab),
    }
