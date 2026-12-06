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
    "MixedPrecisionResult",
    "MupSweep",
    "ObjectiveBatch",
    "ProbeResult",
    "SpecialTokens",
]

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

IGNORE = -1
"""The target id that the pretraining losses skip (``cross_entropy(ignore_index=IGNORE)``)."""


@dataclass(frozen=True)
class SpecialTokens:
    """Ids of the special tokens appended after a base vocabulary of ``base`` symbols.

    ``mask`` is BERT's ``[MASK]``; ``prefix``, ``suffix`` and ``middle`` are the
    fill-in-the-middle sentinels; ``sentinels`` are T5's ``<extra_id_i>`` span markers.
    ``size`` is the full vocabulary, to pass to a model.
    """

    base: int
    mask: int
    prefix: int
    suffix: int
    middle: int
    sentinels: tuple[int, ...]

    @property
    def size(self) -> int:
        """The vocabulary size with every special token."""
        return self.base + 4 + len(self.sentinels)


@dataclass(frozen=True)
class ObjectiveBatch:
    """Model ``inputs`` ``(B, T)`` and the ``targets`` to predict at each position.

    ``targets`` holds :data:`IGNORE` where a position carries no loss; for multi-token
    prediction it is ``(B, T, k)``, column ``j`` being the token ``j + 1`` steps ahead.
    ``replaced`` marks the positions an ELECTRA generator changed (else ``None``).
    """

    inputs: IntArray
    targets: IntArray
    replaced: BoolArray | None = None

    @property
    def predicted_fraction(self) -> float:
        """The fraction of target entries that carry a loss."""
        return float(np.mean(self.targets != IGNORE))


@dataclass(frozen=True)
class ClassificationTask:
    """Token windows ``ids`` ``(n, T)`` with binary ``labels`` (1 = corrupted)."""

    ids: IntArray
    labels: IntArray


@dataclass(frozen=True)
class ProbeResult:
    """A ridge-regression linear probe: train and test accuracy and its ``weights``."""

    train_accuracy: float
    test_accuracy: float
    weights: FloatArray


@dataclass(frozen=True)
class MixedPrecisionResult:
    """A float16 training run: ``losses`` (``nan`` once diverged), the loss ``scales``
    used, which steps were ``skipped`` for overflow, and the fraction of gradient entries
    that flushed to zero in float16 at each step (``underflow``)."""

    losses: FloatArray
    scales: FloatArray
    skipped: BoolArray
    underflow: FloatArray

    @property
    def diverged(self) -> bool:
        """Whether the weights became non-finite."""
        return bool(np.isnan(self.losses).any())


@dataclass(frozen=True)
class MupSweep:
    """Final training ``losses`` ``(len(widths), len(lrs))`` of a width-by-LR sweep."""

    parametrization: str
    widths: IntArray
    lrs: FloatArray
    losses: FloatArray

    @property
    def best_lrs(self) -> FloatArray:
        """The learning rate with the lowest loss at each width."""
        return self.lrs[np.argmin(self.losses, axis=1)]


@dataclass(frozen=True)
class DedupResult:
    """``text`` after removing ``removed`` characters that repeat earlier substrings of
    at least ``min_length`` characters, starting at the positions ``spans``."""

    text: str
    removed: int
    min_length: int
    spans: IntArray


@dataclass(frozen=True)
class ExtractionResult:
    """Greedy verbatim extraction: for each prompt, the fraction of the true
    continuation reproduced before the first error (``matched``) and whether all of it
    was (``exact``)."""

    matched: FloatArray
    exact: BoolArray

    @property
    def rate(self) -> float:
        """The fraction of prompts whose continuation was extracted exactly."""
        return float(np.mean(self.exact))


@dataclass(frozen=True)
class DoReMiResult:
    """Domain ``weights`` at every step ``(steps, k)``, their ``average`` (the DoReMi
    mixture) and the per-domain ``excess`` losses ``(steps, k)``."""

    domains: tuple[str, ...]
    weights: FloatArray
    average: FloatArray
    excess: FloatArray
