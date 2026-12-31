"""Image-caption pairs from the shapes generator, with a word vocabulary and held-out combinations.

Captions follow the fixed grammar of ``generativeaikit.datasets.caption``, ``"a {size} {colour}
{shape} in the {position}"``, so every caption can be parsed back into its attributes and
a generated caption can be scored attribute by attribute (Mansimov et al., 2016).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit import datasets as ds
from generativeaikit.multimodal.core.base import AttributeScores, ImageText, IntArray

__all__ = [
    "BOS",
    "CAPTION_WORDS",
    "EOS",
    "HELD_OUT",
    "PAD",
    "POSITIONS",
    "SIZES",
    "attribute_scores",
    "caption_of",
    "decode_captions",
    "encode_captions",
    "image_text",
    "parse_caption",
]

POSITIONS: tuple[str, ...] = ("top left", "top right", "bottom left", "bottom right")
"""The four quadrants a shape can sit in."""

SIZES: tuple[str, ...] = ("small", "large")
"""The two shape sizes."""

CAPTION_WORDS: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "a",
    "in",
    "the",
    *SIZES,
    *ds.COLOURS,
    *ds.SHAPES,
    "top",
    "bottom",
    "left",
    "right",
)
"""The caption vocabulary; ids are positions in this tuple."""

PAD, BOS, EOS = 0, 1, 2
_INDEX = {w: i for i, w in enumerate(CAPTION_WORDS)}

HELD_OUT: tuple[tuple[str, str], ...] = (
    ("red", "circle"),
    ("green", "square"),
    ("blue", "triangle"),
    ("yellow", "bar"),
)
"""Default (colour, shape) combinations kept out of training; each word is still seen."""


def encode_captions(captions: Sequence[str]) -> IntArray:
    """Word ids of captions that follow the grammar.

    Parameters
    ----------
    captions : sequence of str
        Captions such as ``"a small red circle in the top left"``.

    Returns
    -------
    numpy.ndarray
        ``(n, 10)`` positions in ``CAPTION_WORDS``: ``<bos>``, the eight words of each
        caption, ``<eos>``.

    Raises
    ------
    ValueError
        A caption does not have eight known words.

    Examples
    --------
    >>> encode_captions(["a small red circle in the top left"])[0, :4]
    array([1, 3, 6, 8])
    """
    out = np.empty((len(captions), 10), dtype=np.int64)
    for i, text in enumerate(captions):
        words = text.split()
        if len(words) != 8 or any(w not in _INDEX for w in words):
            raise ValueError(f"not a caption of the grammar: {text!r}")
        out[i] = [BOS, *(_INDEX[w] for w in words), EOS]
    return out


def decode_captions(ids: IntArray) -> tuple[str, ...]:
    """Words of each row of ``(n, T)`` ids, skipping ``<bos>`` and stopping at ``<eos>``.

    ``<pad>`` and ids outside the vocabulary are skipped too.

    Parameters
    ----------
    ids : numpy.ndarray
        ``(n, T)`` integer ids, positions in ``CAPTION_WORDS``.

    Returns
    -------
    tuple of str
        One text per row, its words joined by spaces.

    Examples
    --------
    >>> decode_captions(encode_captions(["a large cyan bar in the bottom right"]))
    ('a large cyan bar in the bottom right',)
    """
    arr = _validation.array(ids, "ids", ndim=2, kind="iu")
    texts = []
    for row in arr:
        words = []
        for i in row:
            if i == EOS:
                break
            if i not in (BOS, PAD) and 0 <= i < len(CAPTION_WORDS):
                words.append(CAPTION_WORDS[i])
        texts.append(" ".join(words))
    return tuple(texts)


def parse_caption(text: str) -> dict[str, str] | None:
    """The attributes of a caption, or ``None`` if it breaks the grammar.

    Parameters
    ----------
    text : str
        The caption to read.

    Returns
    -------
    dict or None
        The words under the keys ``"size"``, ``"colour"``, ``"shape"`` and ``"position"``,
        or ``None``.

    Examples
    --------
    >>> parse_caption("a small blue bar in the top right")["position"]
    'top right'
    >>> parse_caption("a blue bar") is None
    True
    """
    w = text.split()
    if len(w) != 8 or w[0] != "a" or w[4:6] != ["in", "the"]:
        return None
    attrs = {"size": w[1], "colour": w[2], "shape": w[3], "position": f"{w[6]} {w[7]}"}
    allowed = {"size": SIZES, "colour": ds.COLOURS, "shape": ds.SHAPES, "position": POSITIONS}
    if any(attrs[k] not in v for k, v in allowed.items()):
        return None
    return attrs


def caption_of(data: ImageText, i: int, colour: int | None = None, shape: int | None = None) -> str:
    """Caption of example ``i``, optionally with its colour or shape index replaced.

    Parameters
    ----------
    data : ImageText
        The pairs to describe.
    i : int
        Row of the example.
    colour : int, optional
        Index into ``COLOURS`` to use instead of the true colour.
    shape : int, optional
        Index into ``SHAPES`` to use instead of the true shape.

    Returns
    -------
    str
        The caption.

    Examples
    --------
    >>> d = image_text(1, seed=0)
    >>> caption_of(d, 0, colour=0, shape=0).split()[2:4]
    ['red', 'circle']
    """
    return ds.caption(
        {
            "size": SIZES[int(data.size[i])],
            "colour": ds.COLOURS[int(data.colour[i]) if colour is None else colour],
            "shape": ds.SHAPES[int(data.shape[i]) if shape is None else shape],
            "position": POSITIONS[int(data.position[i])],
        }
    )


def image_text(
    n: int,
    size: int = 8,
    held_out: Sequence[tuple[str, str]] = HELD_OUT,
    seed: int = 0,
) -> ImageText:
    """``n`` shape images with captions, word ids and a held-out-combination mask.

    Parameters
    ----------
    n : int
        Number of pairs.
    size : int, default 8
        Image side in pixels, 8 or 16.
    held_out : sequence of tuple of str, default HELD_OUT
        (colour, shape) pairs whose images get ``train = False``.
    seed : int, default 0
        Seed of ``generativeaikit.datasets.shapes``.

    Returns
    -------
    ImageText
        The pairs.

    Raises
    ------
    ValueError
        An unknown colour or shape in ``held_out``.

    Examples
    --------
    >>> d = image_text(200, seed=0)
    >>> d.tokens.shape, bool(d.train.any() and not d.train.all())
    ((200, 10), True)
    """
    _validation.integer(n, "n", 1)
    for colour, shape in held_out:
        if colour not in ds.COLOURS or shape not in ds.SHAPES:
            raise ValueError(f"unknown held-out combination {(colour, shape)!r}")
    raw = ds.shapes(n, size=size, seed=seed)
    captions = tuple(raw.captions)
    position = np.array([POSITIONS.index(parse_caption(c)["position"]) for c in captions])  # type: ignore[index]
    held = {(ds.COLOURS.index(c), ds.SHAPES.index(s)) for c, s in held_out}
    train = np.array(
        [(int(c), int(s)) not in held for c, s in zip(raw.colour, raw.shape, strict=True)]
    )
    return ImageText(
        images=np.asarray(raw.images, dtype=np.float64),
        tokens=encode_captions(captions),
        captions=captions,
        shape=np.asarray(raw.shape, dtype=np.int64),
        colour=np.asarray(raw.colour, dtype=np.int64),
        size=np.asarray(raw.size, dtype=np.int64),
        position=position.astype(np.int64),
        train=train,
    )


def attribute_scores(captions: Sequence[str], data: ImageText) -> AttributeScores:
    """Score generated ``captions`` against the true attributes of ``data``.

    Parameters
    ----------
    captions : sequence of str
        One generated caption per example of ``data``.
    data : ImageText
        The examples the captions describe.

    Returns
    -------
    AttributeScores
        Fraction right for each attribute and for all four together. A caption that breaks
        the grammar is wrong on every attribute.

    Raises
    ------
    ValueError
        ``captions`` and ``data`` differ in length.

    Examples
    --------
    >>> d = image_text(5, seed=1)
    >>> attribute_scores(d.captions, d).exact
    1.0
    """
    if len(captions) != len(data.captions):
        raise ValueError("captions and data must have the same length")
    keys = ("shape", "colour", "size", "position")
    hits = np.zeros((len(captions), 4), dtype=bool)
    for i, (got, want) in enumerate(zip(captions, data.captions, strict=True)):
        g, w = parse_caption(got), parse_caption(want)
        if g is not None and w is not None:
            hits[i] = [g[k] == w[k] for k in keys]
    m = hits.mean(axis=0)
    return AttributeScores(
        float(m[0]), float(m[1]), float(m[2]), float(m[3]), float(hits.all(axis=1).mean())
    )
