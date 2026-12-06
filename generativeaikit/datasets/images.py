"""Tiny synthetic images: coloured shapes with captions, and a seven-segment digit font.

Every image is drawn from its attributes, so the attributes are exact labels:
classifiers, VAEs, diffusion models and text-to-image models can be checked
against them. No faces or real people appear (D3).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation

__all__ = [
    "COLOURS",
    "SHAPES",
    "DigitImages",
    "ShapeImages",
    "caption",
    "digits",
    "shapes",
]

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]

SHAPES = ("circle", "square", "triangle", "bar")
"""tuple of str: Shape names; :attr:`ShapeImages.shape` indexes this."""

COLOURS = ("red", "green", "blue", "yellow", "magenta", "cyan")
"""tuple of str: Colour names; :attr:`ShapeImages.colour` indexes this."""

_PALETTE = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=np.float64
)
_SIZES = ("small", "large")
_POSITIONS = ("top left", "top right", "bottom left", "bottom right")
_IMAGE_SIZES = (8, 16)

# seven-segment font on a 7x4 grid: segment -> (rows, cols) it lights
_SEGMENT_CELLS = {
    "a": (slice(0, 1), slice(0, 4)),
    "b": (slice(0, 4), slice(3, 4)),
    "c": (slice(3, 7), slice(3, 4)),
    "d": (slice(6, 7), slice(0, 4)),
    "e": (slice(3, 7), slice(0, 1)),
    "f": (slice(0, 4), slice(0, 1)),
    "g": (slice(3, 4), slice(0, 4)),
}
_DIGIT_SEGMENTS = (
    "abcdef",
    "bc",
    "abdeg",
    "abcdg",
    "bcfg",
    "acdfg",
    "acdefg",
    "abc",
    "abcdefg",
    "abcdfg",
)


def _font() -> FloatArray:
    glyphs = np.zeros((10, 7, 4), dtype=np.float64)
    for digit, segments in enumerate(_DIGIT_SEGMENTS):
        for seg in segments:
            glyphs[digit][_SEGMENT_CELLS[seg]] = 1.0
    return glyphs


_FONT = _font()


def _check_size(size: int) -> None:
    if size not in _IMAGE_SIZES:
        raise ValueError(f"size must be 8 or 16, not {size!r}")


@dataclass(frozen=True)
class ShapeImages:
    """One coloured shape per RGB image, with its attributes and caption.

    Attributes
    ----------
    images
        ``(n, size, size, 3)`` values in [0, 1] on a black background.
    shape, colour, size
        ``(n,)`` indices into :data:`SHAPES`, :data:`COLOURS` and ``("small", "large")``.
    row, col
        ``(n,)`` pixel centre of each shape.
    palette
        ``(len(COLOURS), 3)`` RGB value of each colour.
    captions
        One :func:`caption` per image.
    """

    images: FloatArray
    shape: IntArray
    colour: IntArray
    size: IntArray
    row: IntArray
    col: IntArray
    palette: FloatArray
    captions: tuple[str, ...]

    def attributes(self, i: int) -> dict[str, str]:
        """Return the named attributes of image ``i``, the input of :func:`caption`."""
        half = self.images.shape[1] / 2
        vertical = "top" if self.row[i] < half else "bottom"
        horizontal = "left" if self.col[i] < half else "right"
        return {
            "shape": SHAPES[self.shape[i]],
            "colour": COLOURS[self.colour[i]],
            "size": _SIZES[self.size[i]],
            "position": f"{vertical} {horizontal}",
        }


def caption(attributes: Mapping[str, str]) -> str:
    """Describe a shape as ``"a {size} {colour} {shape} in the {position}"``.

    Parameters
    ----------
    attributes
        Keys ``"shape"``, ``"colour"``, ``"size"`` (small or large) and
        ``"position"`` (``"top left"``, ``"bottom right"``, ...).

    Returns
    -------
    str
        The caption, from a fixed grammar so that it can be parsed back.

    Raises
    ------
    KeyError
        A key is missing.
    ValueError
        A value is not one of the allowed ones.

    References
    ----------
    Mansimov, E. et al. (2016). Generating images from captions with attention. ICLR.

    Examples
    --------
    >>> caption({"shape": "circle", "colour": "blue", "size": "small", "position": "bottom left"})
    'a small blue circle in the bottom left'
    """
    allowed = {"shape": SHAPES, "colour": COLOURS, "size": _SIZES, "position": _POSITIONS}
    for key, values in allowed.items():
        if attributes[key] not in values:
            raise ValueError(f"{key} must be one of {values}, not {attributes[key]!r}")
    a = attributes
    return f"a {a['size']} {a['colour']} {a['shape']} in the {a['position']}"


def shapes(n: int, size: int = 8, seed: int = 0) -> ShapeImages:
    """Draw ``n`` random coloured shapes on ``size x size`` RGB images.

    Each image has one circle, square, triangle or bar of radius 2 (small) or
    3 (large) pixels, doubled at size 16, in one palette colour, centred so
    that it fits on the image.

    Parameters
    ----------
    n
        Number of images.
    size
        Side length, 8 or 16.
    seed
        Random seed.

    Returns
    -------
    ShapeImages
        Images, attributes and captions.

    Raises
    ------
    ValueError
        ``size`` is not 8 or 16.

    References
    ----------
    Matthey, L. et al. (2017). dSprites: disentanglement testing sprites dataset.

    Examples
    --------
    >>> s = shapes(1, seed=0)
    >>> s.images.shape, s.captions[0]
    ((1, 8, 8, 3), 'a large yellow bar in the top left')
    """
    _validation.integer(n, "n", 1)
    _validation.seed(seed)
    _check_size(size)
    rng = np.random.default_rng(seed)
    kind = rng.integers(0, len(SHAPES), size=n)
    colour = rng.integers(0, len(COLOURS), size=n)
    big = rng.integers(0, 2, size=n)
    radius = (2 + big) * (size // 8)
    row = rng.integers(radius, size - radius)
    col = rng.integers(radius, size - radius)
    grid = np.arange(size)
    dr = grid[None, :, None] - row[:, None, None]
    dc = grid[None, None, :] - col[:, None, None]
    s = radius[:, None, None]
    masks = np.stack(
        [
            dr**2 + dc**2 <= s**2,
            np.maximum(np.abs(dr), np.abs(dc)) <= s,
            (np.abs(dr) <= s) & (2 * np.abs(dc) <= dr + s),
            (3 * np.abs(dr) <= s) & (np.abs(dc) <= s),
        ]
    )
    mask = masks[kind, np.arange(n)]
    images = mask[..., None] * _PALETTE[colour][:, None, None, :]
    result = ShapeImages(
        images=images,
        shape=kind.astype(np.int64),
        colour=colour.astype(np.int64),
        size=big.astype(np.int64),
        row=row.astype(np.int64),
        col=col.astype(np.int64),
        palette=_PALETTE.copy(),
        captions=(),
    )
    captions = tuple(caption(result.attributes(i)) for i in range(n))
    return ShapeImages(**{**result.__dict__, "captions": captions})


@dataclass(frozen=True)
class DigitImages:
    """Seven-segment digits at random positions.

    Attributes
    ----------
    images
        ``(n, size, size)`` values in {0, 1}.
    labels
        ``(n,)`` digit shown, 0 to 9.
    offset
        ``(n, 2)`` row and column of the glyph's top-left pixel.
    """

    images: FloatArray
    labels: IntArray
    offset: IntArray


def digits(n: int, size: int = 8, seed: int = 0) -> DigitImages:
    """Draw ``n`` random seven-segment digits, a font-rendered stand-in for MNIST.

    The glyph is 7 x 4 pixels at size 8 and 14 x 8 at size 16, placed at a
    uniform random offset.

    Parameters
    ----------
    n
        Number of images.
    size
        Side length, 8 or 16.
    seed
        Random seed.

    Returns
    -------
    DigitImages
        Images, labels and glyph offsets.

    Raises
    ------
    ValueError
        ``size`` is not 8 or 16.

    References
    ----------
    LeCun, Y. et al. (1998). Gradient-based learning applied to document
    recognition. Proceedings of the IEEE 86(11).

    Examples
    --------
    >>> d = digits(1, seed=0)
    >>> int(d.labels[0]), d.images[0].sum()
    (8, np.float64(20.0))
    """
    _validation.integer(n, "n", 1)
    _validation.seed(seed)
    _check_size(size)
    rng = np.random.default_rng(seed)
    f = size // 8
    glyphs = np.kron(_FONT, np.ones((f, f)))
    h, w = glyphs.shape[1:]
    labels = rng.integers(0, 10, size=n)
    offset = np.stack(
        [rng.integers(0, size - h + 1, size=n), rng.integers(0, size - w + 1, size=n)], axis=1
    )
    images = np.zeros((n, size, size), dtype=np.float64)
    rows = offset[:, 0, None, None] + np.arange(h)[None, :, None]
    cols = offset[:, 1, None, None] + np.arange(w)[None, None, :]
    images[np.arange(n)[:, None, None], rows, cols] = glyphs[labels]
    return DigitImages(
        images=images, labels=labels.astype(np.int64), offset=offset.astype(np.int64)
    )
