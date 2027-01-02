"""Frozen result dataclasses shared by :mod:`generativeaikit.pretraining`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "IGNORE",
    "ClassificationTask",
    "DedupResult",
    "DoReMiResult",
    "ExtractionResult",
    "FewShotDocuments",
    "MixedPrecisionResult",
    "MupSweep",
    "ObjectiveBatch",
    "ProbeResult",
    "SpecialTokens",
    "StoryGrade",
    "WebDocuments",
]

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

IGNORE = -1
"""The target id that the pretraining losses skip (``cross_entropy(ignore_index=IGNORE)``)."""


@dataclass(frozen=True)
class SpecialTokens:
    """Ids of the special tokens appended after a base vocabulary.

    Attributes
    ----------
    base : int
        Size of the base vocabulary, whose ids are ``0 .. base - 1``.
    mask : int
        BERT's ``[MASK]``.
    prefix : int
        Fill-in-the-middle marker before the prefix.
    suffix : int
        Fill-in-the-middle marker before the suffix.
    middle : int
        Fill-in-the-middle marker before the middle.
    sentinels : tuple of int
        T5's ``<extra_id_i>`` span markers.
    """

    base: int
    mask: int
    prefix: int
    suffix: int
    middle: int
    sentinels: tuple[int, ...]

    @property
    def size(self) -> int:
        """The vocabulary size to pass to a model, counting every special token."""
        return self.base + 4 + len(self.sentinels)


@dataclass(frozen=True)
class ObjectiveBatch:
    """What a model reads and what it must predict at each position.

    Attributes
    ----------
    inputs : numpy.ndarray
        ``(B, T)`` token ids.
    targets : numpy.ndarray
        ``(B, T)`` ids to predict, :data:`~generativeaikit.pretraining.core.base.IGNORE`
        where a position carries no loss. For multi-token prediction ``(B, T, k)``, column
        ``j`` being the token ``j + 1`` steps ahead.
    replaced : numpy.ndarray or None
        ``(B, T)`` booleans marking replaced tokens, for
        :func:`~generativeaikit.pretraining.visualizers.plots.plot_objective` to highlight.
        The collators of this package leave it ``None``.
    """

    inputs: IntArray
    targets: IntArray
    replaced: BoolArray | None = None

    @property
    def predicted_fraction(self) -> float:
        """The fraction of target entries that carry a loss, between 0 and 1."""
        return float(np.mean(self.targets != IGNORE))


@dataclass(frozen=True)
class ClassificationTask:
    """Labelled token windows for a binary classification task.

    Attributes
    ----------
    ids : numpy.ndarray
        ``(n, T)`` token ids.
    labels : numpy.ndarray
        ``(n,)`` labels: 1 for a corrupted window, 0 for real text.
    """

    ids: IntArray
    labels: IntArray


@dataclass(frozen=True)
class ProbeResult:
    """A fitted ridge-regression linear probe.

    Attributes
    ----------
    train_accuracy : float
        Fraction of training rows classified correctly.
    test_accuracy : float
        Fraction of test rows classified correctly.
    weights : numpy.ndarray
        ``(d + 1,)`` weights of the standardized features, the bias last.
    """

    train_accuracy: float
    test_accuracy: float
    weights: FloatArray


@dataclass(frozen=True)
class MixedPrecisionResult:
    """The record of a float16 training run, one entry per step.

    Attributes
    ----------
    losses : numpy.ndarray
        ``(steps,)`` unscaled training losses, ``nan`` after the run diverged.
    scales : numpy.ndarray
        ``(steps,)`` loss scale used at each step.
    skipped : numpy.ndarray
        ``(steps,)`` booleans, ``True`` where an overflow cancelled the update.
    underflow : numpy.ndarray
        ``(steps,)`` fraction of the non-zero gradient entries that became 0 in float16.
    """

    losses: FloatArray
    scales: FloatArray
    skipped: BoolArray
    underflow: FloatArray

    @property
    def diverged(self) -> bool:
        """Whether any recorded loss is ``nan``, which marks a run that stopped early."""
        return bool(np.isnan(self.losses).any())


@dataclass(frozen=True)
class MupSweep:
    """Final training losses of a sweep over widths and learning rates.

    Attributes
    ----------
    parametrization : str
        ``"sp"`` or ``"mup"``.
    widths : numpy.ndarray
        ``(w,)`` hidden widths.
    lrs : numpy.ndarray
        ``(r,)`` base learning rates.
    losses : numpy.ndarray
        ``(w, r)`` final losses in nats, ``inf`` for a run that diverged.
    """

    parametrization: str
    widths: IntArray
    lrs: FloatArray
    losses: FloatArray

    @property
    def best_lrs(self) -> FloatArray:
        """The learning rate with the lowest loss at each width, shape ``(w,)``."""
        return self.lrs[np.argmin(self.losses, axis=1)]


@dataclass(frozen=True)
class DedupResult:
    """A text after removing repeated passages.

    Attributes
    ----------
    text : str
        The text that is left.
    removed : int
        Number of characters removed.
    min_length : int
        Length of the shortest repeat that was removed, in characters.
    spans : numpy.ndarray
        ``(k, 2)`` start and stop of each removed stretch, as character positions in the
        original text.
    """

    text: str
    removed: int
    min_length: int
    spans: IntArray


@dataclass(frozen=True)
class ExtractionResult:
    """How much of each true continuation greedy decoding reproduced.

    Attributes
    ----------
    matched : numpy.ndarray
        ``(n,)`` fraction of positions where the generated token is the true one. Positions
        after a first error still count.
    exact : numpy.ndarray
        ``(n,)`` booleans, ``True`` where every position matches.
    """

    matched: FloatArray
    exact: BoolArray

    @property
    def rate(self) -> float:
        """The fraction of prompts whose whole continuation was reproduced, from 0 to 1."""
        return float(np.mean(self.exact))


@dataclass(frozen=True)
class DoReMiResult:
    """The domain weights found by a DoReMi proxy run.

    Attributes
    ----------
    domains : tuple of str
        Name of each of the ``k`` domains.
    weights : numpy.ndarray
        ``(steps, k)`` weights after each step; every row sums to 1.
    average : numpy.ndarray
        ``(k,)`` mean of the weights over the steps, the mixture to train the final model
        on.
    excess : numpy.ndarray
        ``(steps, k)`` excess loss of each domain, in nats.
    """

    domains: tuple[str, ...]
    weights: FloatArray
    average: FloatArray
    excess: FloatArray


@dataclass(frozen=True)
class WebDocuments:
    """A synthetic web crawl with the kind of every document.

    Attributes
    ----------
    texts : tuple of str
        The documents.
    kinds : tuple of str
        ``"prose"`` or the kind of junk, one per document.
    """

    texts: tuple[str, ...]
    kinds: tuple[str, ...]

    @property
    def is_prose(self) -> BoolArray:
        """Which documents are worth keeping."""
        return np.array([kind == "prose" for kind in self.kinds])


@dataclass(frozen=True)
class FewShotDocuments:
    """Documents that each solve one hidden task several times.

    Attributes
    ----------
    ids : numpy.ndarray
        ``(n, 2 shots + 2)`` token ids ``x1 y1 x2 y2 ...``: ``shots`` solved examples, then
        the query and its answer.
    task : numpy.ndarray
        ``(n,)`` index of the task of each document.
    """

    ids: IntArray
    task: IntArray


@dataclass(frozen=True)
class StoryGrade:
    """Marks of one generated story, each from 0 to 1.

    Attributes
    ----------
    spelling : float
        Fraction of words that the training stories can contain.
    grammar : float
        Fraction of sentences that fit one of the sentence patterns.
    consistency : float
        Fraction of later mentions of a name or a toy that refer to one already introduced.
    """

    spelling: float
    grammar: float
    consistency: float
