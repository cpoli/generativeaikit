"""Frozen result dataclasses shared by :mod:`generativeaikit.multimodal`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

__all__ = [
    "AttributeScores",
    "Blobs",
    "CCAResult",
    "ImageText",
    "Lexicon",
    "OpenQuestions",
    "PollScores",
    "Questions",
    "ResidualCodebooks",
    "Scenes",
    "ToneSpeech",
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
        """``(n, H * W * 3)`` images flattened row by row, the three channels of a pixel
        together.
        """
        return np.asarray(self.images.reshape(len(self.images), -1), dtype=np.float64)

    @property
    def combination(self) -> IntArray:
        """``(n,)`` index of each (colour, shape) pair, ``colour * 4 + shape``, from 0 to 23."""
        return np.asarray(self.colour * 4 + self.shape, dtype=np.int64)


@dataclass(frozen=True)
class AttributeScores:
    """How often generated captions or images get each attribute right.

    Attributes
    ----------
    shape : float
        Fraction with the right shape; an unparseable caption counts as wrong on
        every attribute.
    colour : float
        Fraction with the right colour.
    size : float
        Fraction with the right size.
    position : float
        Fraction with the right position.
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
        """Number of quantization stages ``S``, which is the number of codes sent per frame."""
        return int(self.codebooks.shape[0])

    @property
    def bits_per_frame(self) -> float:
        """:math:`S \\log_2 K`, the bits needed to send the ``S`` codes of one frame."""
        S, K, _ = self.codebooks.shape
        return float(S * np.log2(K))


@dataclass(frozen=True)
class CCAResult:
    """Paired directions of two sets of variables, most correlated first.

    Attributes
    ----------
    correlations : numpy.ndarray
        ``(k,)`` canonical correlations, from large to small.
    x_weights : numpy.ndarray
        ``(p, k)`` weights of the first set, one column per direction.
    y_weights : numpy.ndarray
        ``(q, k)`` weights of the second set.
    x_mean : numpy.ndarray
        ``(p,)`` mean of the first set.
    y_mean : numpy.ndarray
        ``(q,)`` mean of the second set.
    """

    correlations: FloatArray
    x_weights: FloatArray
    y_weights: FloatArray
    x_mean: FloatArray
    y_mean: FloatArray

    def project_x(self, x: FloatArray) -> FloatArray:
        """Map rows of the first set to their canonical variates.

        Parameters
        ----------
        x : numpy.ndarray
            ``(n, p)`` items described by the first set of variables;
            the training mean is subtracted.

        Returns
        -------
        numpy.ndarray
            ``(n, k)``, one column per canonical direction, most correlated first.
        """
        return np.asarray((x - self.x_mean) @ self.x_weights, dtype=np.float64)

    def project_y(self, y: FloatArray) -> FloatArray:
        """Map rows of the second set to their canonical variates.

        Parameters
        ----------
        y : numpy.ndarray
            ``(n, q)`` items described by the second set of variables;
            the training mean is subtracted.

        Returns
        -------
        numpy.ndarray
            ``(n, k)``, one column per canonical direction, most correlated first.
        """
        return np.asarray((y - self.y_mean) @ self.y_weights, dtype=np.float64)


@dataclass(frozen=True)
class OpenQuestions:
    """Open questions about shape images, such as "what colour is the bar?".

    Attributes
    ----------
    index : numpy.ndarray
        ``(m,)`` the image each question is about.
    kind : numpy.ndarray
        ``(m,)`` attribute asked for: 0 colour, 1 size, 2 position.
    shape : numpy.ndarray
        ``(m,)`` shape the question names, an index into ``SHAPES``.
    answer : numpy.ndarray
        ``(m,)`` index into ``ANSWERS``.
    """

    index: IntArray
    kind: IntArray
    shape: IntArray
    answer: IntArray


@dataclass(frozen=True)
class PollScores:
    """Scores of a model polled with "is there a ... in the image?".

    Attributes
    ----------
    accuracy : float
        Fraction of questions answered correctly.
    precision : float
        Fraction of the "yes" answers that are right; NaN without any.
    recall : float
        Fraction of the objects present that are found.
    f1 : float
        Harmonic mean of precision and recall.
    yes_rate : float
        Fraction of questions answered "yes"; half of them should be.
    hallucination_rate : float
        Fraction of the absent objects that the model claims to see.
    """

    accuracy: float
    precision: float
    recall: float
    f1: float
    yes_rate: float
    hallucination_rate: float


@dataclass(frozen=True)
class Scenes:
    """Images of several objects, some of which usually appear together.

    Attributes
    ----------
    images : numpy.ndarray
        ``(n, 12, 12, 3)`` images: a 3 by 3 grid of cells of 4 by 4 pixels.
    present : numpy.ndarray
        ``(n, 8)`` boolean, which of the ``OBJECTS`` each image shows.
    """

    images: FloatArray
    present: BoolArray


@dataclass(frozen=True)
class ToneSpeech:
    """Synthetic utterances: sequences of tones with their transcripts.

    Attributes
    ----------
    waves : numpy.ndarray
        ``(n, 80 T)`` waveforms at 8000 Hz.
    features : numpy.ndarray
        ``(n, T, 24)`` log spectrum of every 10 ms frame, 100 to 2400 Hz, standardized over
        the whole set.
    labels : numpy.ndarray
        ``(n, 6)`` transcripts of symbols from 1 up, padded with 0 at the end.
    alignment : numpy.ndarray
        ``(n, T)`` symbol sounding in each frame, 0 for silence.
    """

    waves: FloatArray
    features: FloatArray
    labels: IntArray
    alignment: IntArray
