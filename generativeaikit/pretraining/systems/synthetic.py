"""Synthetic training text: short stories from a small grammar, and a marker for them.

TinyStories had GPT-3.5 and GPT-4 write children's stories and GPT-4 mark what small models
wrote after training on them. Here a template writes the stories and rules mark them.
"""

from __future__ import annotations

import re

import numpy as np

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.pretraining.core.base import StoryGrade

__all__ = ["grade_story", "template_stories"]

_NAMES = ("Tom", "Sam", "Lily", "Ben", "Mia", "Max", "Sue", "Tim")
_ANIMALS = ("cat", "dog", "bird", "frog", "fox", "bear")
_THINGS = ("ball", "hat", "kite", "cake", "book", "shoe")
_COLOURS = ("red", "blue", "green", "big", "small", "old")
_PLACES = ("park", "house", "tree", "lake", "hill", "garden")

_N, _A, _T, _C, _P = (
    "(" + "|".join(words) + ")" for words in (_NAMES, _ANIMALS, _THINGS, _COLOURS, _PLACES)
)
_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        rf"Once there was a {_A} named {_N}",
        rf"{_N} had a {_C} {_T}",
        rf"One day {_N} lost the {_T} at the {_P}",
        rf"{_N} was (?:sad|happy)",
        rf"A {_A} named {_N} found the {_T}",
        rf"{_N} gave the {_T} to {_N}",
    )
)
_WORDS = frozenset(
    [
        "Once",
        "there",
        "was",
        "a",
        "named",
        "had",
        "One",
        "day",
        "lost",
        "the",
        "at",
        "sad",
        "happy",
        "A",
        "found",
        "gave",
        "to",
    ]
).union(_NAMES, _ANIMALS, _THINGS, _COLOURS, _PLACES)


def template_stories(n: int, seed: int = DEFAULT_SEED) -> tuple[str, ...]:
    """Short stories about a lost toy, written by filling in a template.

    Every story introduces a hero, a toy and a helper, and has to use the same names and
    the same toy to the end. There are 362,880 different ones.

    Parameters
    ----------
    n
        Number of stories.
    seed
        Seed of the random draws.

    Returns
    -------
    tuple of str
        The stories, each on one line without a newline.

    Examples
    --------
    >>> story = generativeaikit.pretraining.template_stories(1, seed=0)[0]
    >>> story.split(". ")[0]
    'Once there was a bear named Max'
    """
    _validation.integer(n, "n", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    stories = []
    for _ in range(n):
        hero, helper = rng.choice(_NAMES, 2, replace=False)
        animal, other = rng.choice(_ANIMALS, 2, replace=False)
        thing, colour, place = (str(rng.choice(w)) for w in (_THINGS, _COLOURS, _PLACES))
        stories.append(
            f"Once there was a {animal} named {hero}. {hero} had a {colour} {thing}. "
            f"One day {hero} lost the {thing} at the {place}. {hero} was sad. "
            f"A {other} named {helper} found the {thing}. "
            f"{helper} gave the {thing} to {hero}. {hero} was happy."
        )
    return tuple(stories)


def grade_story(story: str) -> StoryGrade:
    """Mark the spelling, grammar and consistency of a story.

    Parameters
    ----------
    story
        Text in the style of :func:`template_stories`. An unfinished last sentence is
        ignored.

    Returns
    -------
    generativeaikit.pretraining.core.base.StoryGrade
        Three marks from 0 to 1; all are 0 when there is no complete sentence.

    References
    ----------
    R. Eldan, Y. Li, "TinyStories: how small can language models be and still speak coherent
    English?", arXiv:2305.07759, 2023, sec. 3.

    Examples
    --------
    >>> generativeaikit.pretraining.grade_story(
    ...     "Once there was a cat named Tom. Sam was sad.")
    StoryGrade(spelling=1.0, grammar=1.0, consistency=0.0)
    """
    sentences = [s.strip() for s in story.split(".")[:-1]]
    words = " ".join(sentences).split()
    if not words:
        return StoryGrade(0.0, 0.0, 0.0)
    spelling = float(np.mean([w in _WORDS for w in words]))
    grammar = float(np.mean([any(p.fullmatch(s) for p in _PATTERNS) for s in sentences]))
    # "a cat named Tom" and "had a red ball" introduce; every other mention refers back.
    known: set[str] = set()
    referred = []
    tracked = {*_NAMES, *_THINGS}
    for sentence in sentences:
        tokens = sentence.split()
        for i, word in enumerate(tokens):
            if word not in tracked:
                continue
            new = tokens[i - 1] == "named" if word in _NAMES else tokens[max(0, i - 2)] == "a"
            if i > 0 and new:
                known.add(word)
            else:
                referred.append(word in known)
    return StoryGrade(spelling, grammar, float(np.mean(referred)) if referred else 0.0)
