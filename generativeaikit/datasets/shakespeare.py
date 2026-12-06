"""The bundled Shakespeare corpus; see ``data/README.md`` for its source and cut points."""

from __future__ import annotations

from functools import cache
from pathlib import Path

__all__ = ["VAL_FRACTION", "shakespeare"]

_PATH = Path(__file__).resolve().parent / "data" / "shakespeare.txt"

VAL_FRACTION = 0.1
"""float: Share of the corpus, taken from its end, in the ``"val"`` split."""


@cache
def _corpus() -> str:
    return _PATH.read_text(encoding="utf-8")


def shakespeare(split: str = "train") -> str:
    """Return the training or validation part of the bundled Shakespeare text.

    The corpus is eight consecutive plays, from *Julius Caesar* to *A Midsummer
    Night's Dream* (about 1 MB). The last
    :data:`~generativeaikit.datasets.shakespeare.VAL_FRACTION` of it, starting at the
    first line break after the cut, is ``"val"``; the rest is ``"train"``. The
    two splits concatenate to the whole corpus.

    Parameters
    ----------
    split
        ``"train"`` or ``"val"``.

    Returns
    -------
    str
        The text of that split.

    Raises
    ------
    ValueError
        ``split`` is not ``"train"`` or ``"val"``.

    References
    ----------
    Project Gutenberg ebook #100, *The Complete Works of William Shakespeare*.

    Examples
    --------
    >>> text = shakespeare("val")
    >>> len(text) < len(shakespeare("train"))
    True
    """
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', not {split!r}")
    text = _corpus()
    cut = text.index("\n", int(len(text) * (1 - VAL_FRACTION))) + 1
    return text[:cut] if split == "train" else text[cut:]
