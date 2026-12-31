"""The small tasks the target models are trained on.

Each generator is seeded and returns plain arrays. The Othello-like games and the shape
images come from :mod:`generativeaikit.datasets`; repeated tokens, the indirect-object template and
the two-token facts are written here because they exist only to be dissected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from generativeaikit import _validation, datasets
from generativeaikit.interpretability.core.base import IntArray

__all__ = [
    "FACT_RELATIONS",
    "IOI_WORDS",
    "FactTask",
    "IOIPrompts",
    "OthelloTask",
    "facts",
    "ioi_prompts",
    "othello_task",
    "repeated_tokens",
    "shape_images",
]

IOI_WORDS = ("when", "and", "went", "to", "the", "store", ",", "gave", "a", "drink")
"""tuple of str: The template words; names are tokens ``0 .. n_names - 1``, words follow."""

FACT_RELATIONS = 2
"""int: Relations per subject in :func:`facts`."""


def repeated_tokens(n: int, half: int, vocab: int, seed: int) -> IntArray:
    """``n`` sequences of ``half`` random tokens followed by the same ``half`` tokens again.

    The second half is predictable only by copying, so its loss measures in-context
    learning (Olsson et al. 2022); ``generativeaikit.datasets.induction`` is the
    single-query version of the same task.

    Parameters
    ----------
    n : int
        Number of sequences.
    half : int
        Length of the repeated block.
    vocab : int
        Number of distinct tokens.
    seed : int
        Seed of the tokens.

    Returns
    -------
    numpy.ndarray of int
        ``(n, 2 * half)`` tokens.

    Examples
    --------
    >>> x = repeated_tokens(2, 4, 10, seed=0)
    >>> x.shape, bool((x[:, :4] == x[:, 4:]).all())
    ((2, 8), True)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(half, "half", minimum=1)
    _validation.integer(vocab, "vocab", minimum=2)
    first = np.random.default_rng(seed).integers(0, vocab, (n, half))
    return np.concatenate([first, first], axis=1).astype(np.int64)


@dataclass(frozen=True)
class IOIPrompts:
    """Indirect-object prompts ``"when A and B went to the store , S gave a drink to"``.

    Attributes
    ----------
    tokens : ndarray of int
        Shape ``(n, 14)``.
        Clean prompts; the answer is the indirect object ``io``.
    corrupted : ndarray of int
        Shape ``(n, 14)``.
        The same prompts with both earlier names replaced by two fresh names (the "ABC"
        distribution of Wang et al.), so no name is repeated.
    io, s : ndarray of int
        Shape ``(n,)``.
        The indirect-object and subject name tokens.
    io_position, s1_position, s2_position : ndarray of int
        Shape ``(n,)``.
        Where the names sit (``s2`` is the repeated subject, always position 9).
    vocab : int
        Number of distinct tokens, names and words.
    """

    tokens: IntArray
    corrupted: IntArray
    io: IntArray
    s: IntArray
    io_position: IntArray
    s1_position: IntArray
    s2_position: IntArray
    vocab: int


def ioi_prompts(n: int, n_names: int = 8, seed: int = 0) -> IOIPrompts:
    """Seeded indirect-object prompts, half ``ABBA`` and half ``BABA`` order.

    Parameters
    ----------
    n : int
        Number of prompts.
    n_names : int, default 8
        Number of distinct names, at least 4.
    seed : int, default 0
        Seed of the names and the order.

    Returns
    -------
    IOIPrompts
        The prompts, their corrupted versions and the name positions.

    Examples
    --------
    >>> p = ioi_prompts(4, seed=0)
    >>> p.tokens.shape, p.vocab, bool((p.tokens[:, 9] == p.s).all())
    ((4, 14), 18, True)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(n_names, "n_names", minimum=4)
    rng = np.random.default_rng(seed)
    w = {word: n_names + i for i, word in enumerate(IOI_WORDS)}
    names = np.stack([rng.permutation(n_names)[:4] for _ in range(n)])
    io, s, c1, c2 = names.T
    abba = np.arange(n) % 2 == 0
    first = np.where(abba, io, s)
    second = np.where(abba, s, io)

    def build(a: IntArray, b: IntArray, subject: IntArray) -> IntArray:
        cols = [w["when"], a, w["and"], b, w["went"], w["to"], w["the"], w["store"], w[","]]
        cols += [subject, w["gave"], w["a"], w["drink"], w["to"]]
        return np.stack([np.broadcast_to(c, (n,)) for c in cols], axis=1).astype(np.int64)

    io_pos = np.where(abba, 1, 3)
    return IOIPrompts(
        tokens=build(first, second, s),
        corrupted=build(np.where(abba, c1, c2), np.where(abba, c2, c1), s),
        io=io.astype(np.int64),
        s=s.astype(np.int64),
        io_position=io_pos.astype(np.int64),
        s1_position=(4 - io_pos).astype(np.int64),
        s2_position=np.full(n, 9, dtype=np.int64),
        vocab=n_names + len(IOI_WORDS),
    )


@dataclass(frozen=True)
class FactTask:
    """Two-token subjects, a relation and an object: ``[s1, s2, r] -> object``.

    Attributes
    ----------
    tokens : ndarray of int
        Shape ``(n_subjects * relations, 3)``.
    objects : ndarray of int
        Shape ``(n_subjects * relations,)``.
        The answer tokens.
    subject : ndarray of int
        Subject index of each row.
    relation : ndarray of int
        Relation index of each row.
    vocab : int
        Size of the vocabulary: first parts, second parts, relations, objects.
    object_offset : int
        Token id of object 0.
    """

    tokens: IntArray
    objects: IntArray
    subject: IntArray
    relation: IntArray
    vocab: int
    object_offset: int


def facts(n_subjects: int = 24, n_parts: int = 8, n_objects: int = 12, seed: int = 0) -> FactTask:
    """A seeded table of facts about subjects named by two tokens each.

    A subject is a distinct pair (first part, second part), so the model has to combine
    both tokens before it can recall: the setting of causal tracing (Meng et al. 2022).

    Parameters
    ----------
    n_subjects : int, default 24
        Number of subjects, at most ``n_parts ** 2``.
    n_parts : int, default 8
        Distinct first parts, and distinct second parts.
    n_objects : int, default 12
        Number of possible answers.
    seed : int, default 0
        Seed of the subjects and the facts.

    Returns
    -------
    FactTask
        One row per subject and relation.

    Raises
    ------
    ValueError
        If ``n_subjects`` exceeds ``n_parts ** 2``.

    Examples
    --------
    >>> f = facts(4, 3, 5, seed=0)
    >>> f.tokens.shape, f.vocab, f.object_offset
    ((8, 3), 13, 8)
    """
    _validation.integer(n_parts, "n_parts", minimum=2)
    _validation.integer(n_subjects, "n_subjects", minimum=1)
    _validation.integer(n_objects, "n_objects", minimum=2)
    if n_subjects > n_parts * n_parts:
        raise ValueError(f"{n_subjects} subjects need more than {n_parts} parts per slot")
    rng = np.random.default_rng(seed)
    pairs = rng.choice(n_parts * n_parts, n_subjects, replace=False)
    first, second = pairs // n_parts, n_parts + pairs % n_parts
    rel0 = 2 * n_parts
    offset = rel0 + FACT_RELATIONS
    answer = rng.integers(0, n_objects, (n_subjects, FACT_RELATIONS))
    subject = np.repeat(np.arange(n_subjects), FACT_RELATIONS)
    relation = np.tile(np.arange(FACT_RELATIONS), n_subjects)
    tokens = np.stack([first[subject], second[subject], rel0 + relation], axis=1)
    return FactTask(
        tokens=tokens.astype(np.int64),
        objects=(offset + answer[subject, relation]).astype(np.int64),
        subject=subject.astype(np.int64),
        relation=relation.astype(np.int64),
        vocab=offset + n_objects,
        object_offset=offset,
    )


@dataclass(frozen=True)
class OthelloTask:
    """Othello-like games as next-move prediction, with the true boards for probing.

    Attributes
    ----------
    inputs, targets : ndarray of int
        Shape ``(n, 31)``.
        ``moves[:, :-1]`` and ``moves[:, 1:]``; padding (after the game ends) is
        :attr:`pad` in the inputs and ``-1`` in the targets.
    board : ndarray of int
        Shape ``(n, 31, 36)``.
        After the move at each position, every square as ``0`` empty, ``1`` the
        player to move next, ``2`` the other player.
    legal : ndarray of bool
        Shape ``(n, 31, 36)``.
        The legal next moves.
    valid : ndarray of bool
        Shape ``(n, 31)``.
        Positions inside a game.
    pad : int
        The padding token (36); the vocabulary is ``pad + 1``.
    """

    inputs: IntArray
    targets: IntArray
    board: IntArray
    legal: np.ndarray
    valid: np.ndarray
    pad: int


def othello_task(n: int, seed: int) -> OthelloTask:
    """Encode ``generativeaikit.datasets.othello`` games for a sequence model.

    The board labels are relative to the player about to move, the encoding under which
    Nanda et al. (2023) found the world model of Li et al. (2023) to be linear.

    Parameters
    ----------
    n : int
        Number of games.
    seed : int
        Seed of the games.

    Returns
    -------
    OthelloTask
        The games with their boards and legal moves.

    Examples
    --------
    >>> t = othello_task(2, seed=0)
    >>> t.inputs.shape, t.board.shape, t.pad
    ((2, 31), (2, 31, 36), 36)
    """
    g = datasets.othello(n, seed=seed)
    cells = datasets.BOARD_SIZE**2
    moves = g.moves.astype(np.int64)
    inputs = np.where(moves[:, :-1] < 0, cells, moves[:, :-1])
    targets = moves[:, 1:].copy()
    boards = g.boards[:, 1:-1].reshape(n, -1, cells).astype(np.int64)
    mover = g.to_move[:, 1:-1, None].astype(np.int64)
    board = np.where(boards == 0, 0, np.where(boards == mover, 1, 2))
    valid = np.arange(moves.shape[1] - 1)[None, :] < g.lengths[:, None]
    return OthelloTask(
        inputs=inputs,
        targets=targets,
        board=board,
        legal=g.legal[:, 1:-1].astype(bool),
        valid=valid,
        pad=cells,
    )


def shape_images(n: int, seed: int) -> tuple[np.ndarray, IntArray, IntArray]:
    """Flattened ``8 x 8`` RGB ``generativeaikit.datasets.shapes`` images with their labels.

    Parameters
    ----------
    n : int
        Number of images.
    seed : int
        Seed of the images.

    Returns
    -------
    x : numpy.ndarray
        ``(n, 192)`` pixels in ``[0, 1]``.
    shape : numpy.ndarray of int
        ``(n,)`` shape labels.
    colour : numpy.ndarray of int
        ``(n,)`` colour labels.

    Examples
    --------
    >>> x, shape, colour = shape_images(3, seed=0)
    >>> x.shape, shape.shape
    ((3, 192), (3,))
    """
    s = datasets.shapes(n, 8, seed=seed)
    x = s.images.reshape(n, -1).astype(float)
    return x, s.shape.astype(np.int64), s.colour.astype(np.int64)
