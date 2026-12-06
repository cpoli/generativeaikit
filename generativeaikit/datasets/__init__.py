"""Shared datasets: one bundled public-domain corpus and seeded synthetic generators.

Everything here is offline and deterministic (PLAN.md, D3 and D5). Nothing
imports the engine, so every domain can use the datasets.

- :func:`shakespeare`: about 1 MB of Shakespeare from Project Gutenberg, split
  into ``"train"`` and ``"val"``.

The rest are pure ``(..., seed)`` generators that return frozen dataclasses
of arrays: character tokenization and batching (``text``), formal languages
(``formal``), arithmetic with a reward oracle (``arithmetic``),
associative recall (``recall``), a toy board game (``boardgame``), 2D
distributions (``distributions``), shape and digit images with captions
(``images``), and tones (``audio``).

>>> from generativeaikit import datasets
>>> datasets.shakespeare("train").startswith("THE TRAGEDY OF JULIUS CAESAR")
True
"""

from generativeaikit.datasets.arithmetic import (
    ARITHMETIC_CHARS,
    ArithmeticProblems,
    ModularAddition,
    arithmetic,
    modular_addition,
    verify,
)
from generativeaikit.datasets.audio import Audio, Chords, chords, tones
from generativeaikit.datasets.boardgame import BOARD_SIZE, OthelloGames, othello
from generativeaikit.datasets.distributions import (
    Points2D,
    checkerboard,
    gaussian_mixture,
    moons,
    rings,
    spirals,
)
from generativeaikit.datasets.formal import (
    PCFG,
    DyckData,
    PCFGSample,
    SequenceTask,
    dyck,
    sequence_task,
    toy_pcfg,
)
from generativeaikit.datasets.images import (
    COLOURS,
    SHAPES,
    DigitImages,
    ShapeImages,
    caption,
    digits,
    shapes,
)
from generativeaikit.datasets.recall import RecallTask, associative_recall, induction
from generativeaikit.datasets.shakespeare import shakespeare
from generativeaikit.datasets.text import Batch, CharTokenizer, batches

__all__ = [
    "shakespeare",
    "Batch",
    "CharTokenizer",
    "batches",
    "PCFG",
    "DyckData",
    "PCFGSample",
    "SequenceTask",
    "dyck",
    "sequence_task",
    "toy_pcfg",
    "ARITHMETIC_CHARS",
    "ArithmeticProblems",
    "ModularAddition",
    "arithmetic",
    "modular_addition",
    "verify",
    "RecallTask",
    "associative_recall",
    "induction",
    "BOARD_SIZE",
    "OthelloGames",
    "othello",
    "Points2D",
    "checkerboard",
    "gaussian_mixture",
    "moons",
    "rings",
    "spirals",
    "COLOURS",
    "SHAPES",
    "DigitImages",
    "ShapeImages",
    "caption",
    "digits",
    "shapes",
    "Audio",
    "Chords",
    "chords",
    "tones",
]
