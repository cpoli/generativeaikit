"""Frozen result dataclasses shared by :mod:`generativeaikit.multimodal`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

__all__ = [
    "AttributeScores",
    "Blobs",
    "ImageText",
    "Lexicon",
    "Questions",
    "ResidualCodebooks",
]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
    BoolArray = npt.NDArray[np.bool_]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    IntArray = FloatArray = BoolArray = np.ndarray


@dataclass(frozen=True)
class ImageText:
    """Synthetic shape images paired with their captions.

    Attributes
    ----------
    images : numpy.ndarray
        ``(n, H, W, 3)`` RGB images in ``[0, 1]``.
    tokens : numpy.ndarray
        ``(n, 10)`` caption word ids: ``<bos>``, eight words, ``<eos>``.
    captions : tuple of str
        The captions as text.
    shape : numpy.ndarray
        ``(n,)`` index into ``SHAPES``.
    colour : numpy.ndarray
        ``(n,)`` index into ``COLOURS``.
    size : numpy.ndarray
        ``(n,)`` 0 for small, 1 for large.
    position : numpy.ndarray
        ``(n,)`` index into ``POSITIONS``.
    train : numpy.ndarray
        ``(n,)`` boolean, false for the held-out (colour, shape) combinations.
    """

    images: FloatArray
    tokens: IntArray
    captions: tuple[str, ...]
    shape: IntArray
    colour: IntArray
    size: IntArray
    position: IntArray
    train: BoolArray

    @property
    def pixels(self) -> FloatArray:
        """``(n, H * W * 3)`` flattened images."""
        return np.asarray(self.images.reshape(len(self.images), -1), dtype=np.float64)

    @property
    def combination(self) -> IntArray:
        """``(n,)`` the (colour, shape) combination index ``colour * 4 + shape``."""
        return np.asarray(self.colour * 4 + self.shape, dtype=np.int64)


@dataclass(frozen=True)
class AttributeScores:
    """How often generated captions or images get each attribute right.

    Attributes
    ----------
    shape, colour, size, position : float
        Fraction correct for that attribute; an unparseable caption counts as wrong.
    exact : float
        Fraction with every attribute correct.
    """

    shape: float
    colour: float
    size: float
    position: float
    exact: float


@dataclass(frozen=True)
class Blobs:
    """Images as bags of discrete region tokens ("blobs").

    Attributes
    ----------
    ids : numpy.ndarray
        ``(n, P)`` blob id of every foreground patch, ``-1`` for background.
    centres : numpy.ndarray
        ``(k, d)`` k-means centres of the patch features.
    """

    ids: IntArray
    centres: FloatArray

    @property
    def bags(self) -> FloatArray:
        """``(n, k + 1)`` indicator of the blobs in each image, last column the null blob."""
        k = len(self.centres)
        out = np.zeros((len(self.ids), k + 1))
        rows, cols = np.nonzero(self.ids >= 0)
        out[rows, self.ids[rows, cols]] = 1.0
        out[:, k] = 1.0
        return out


@dataclass(frozen=True)
class Lexicon:
    """A word-given-blob translation table learned by EM.

    Attributes
    ----------
    table : numpy.ndarray
        ``(k + 1, V)`` :math:`t(w \\mid b)`, each row a distribution; last row the null blob.
    log_likelihood : numpy.ndarray
        ``(iterations,)`` data log-likelihood before each M-step.
    """

    table: FloatArray
    log_likelihood: FloatArray


@dataclass(frozen=True)
class Questions:
    """Yes/no questions about the attributes of shape images.

    Attributes
    ----------
    index : numpy.ndarray
        ``(m,)`` the image each question is about.
    tokens : numpy.ndarray
        ``(m, 2)`` caption-vocabulary ids of the asked value (``<pad>``-filled), e.g.
        ``red`` or ``top left``.
    kind : numpy.ndarray
        ``(m,)`` 0 shape, 1 colour, 2 size, 3 position.
    answer : numpy.ndarray
        ``(m,)`` 1 for yes, 0 for no.
    """

    index: IntArray
    tokens: IntArray
    kind: IntArray
    answer: IntArray


@dataclass(frozen=True)
class ResidualCodebooks:
    """The codebooks of a residual vector quantizer.

    Attributes
    ----------
    codebooks : numpy.ndarray
        ``(S, K, d)``: stage ``s`` quantizes what stages ``0..s-1`` left over.
    """

    codebooks: FloatArray

    @property
    def stages(self) -> int:
        """Number of stages ``S``."""
        return int(self.codebooks.shape[0])

    @property
    def bits_per_frame(self) -> float:
        """:math:`S \\log_2 K` bits to send one frame."""
        S, K, _ = self.codebooks.shape
        return float(S * np.log2(K))
