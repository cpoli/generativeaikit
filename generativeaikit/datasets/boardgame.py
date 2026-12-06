"""A toy board game: random legal 6x6 Othello games with the board after every move.

A sequence model trained only on the move lists can be probed for the board
state it never saw, which is the Othello-GPT world-model experiment that
``interpretability`` reproduces at small scale.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation

__all__ = ["BOARD_SIZE", "OthelloGames", "othello"]

BOARD_SIZE = 6
"""int: Side length of the board; squares are numbered ``row * BOARD_SIZE + col``."""

_SQUARES = BOARD_SIZE * BOARD_SIZE
_MAX_MOVES = _SQUARES - 4
_DIRECTIONS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


def _rays() -> npt.NDArray[np.intp]:
    """``R[s, d, t]``: the square ``t + 1`` steps from ``s`` in direction ``d``, or a sentinel."""
    R = np.full((_SQUARES, len(_DIRECTIONS), BOARD_SIZE - 1), _SQUARES, dtype=np.intp)
    for s in range(_SQUARES):
        r, c = divmod(s, BOARD_SIZE)
        for d, (dr, dc) in enumerate(_DIRECTIONS):
            for t in range(BOARD_SIZE - 1):
                i, j = r + (t + 1) * dr, c + (t + 1) * dc
                if 0 <= i < BOARD_SIZE and 0 <= j < BOARD_SIZE:
                    R[s, d, t] = i * BOARD_SIZE + j
    return R


_RAYS = _rays()


@dataclass(frozen=True)
class OthelloGames:
    """Random legal games on a 6x6 board (1 = black, -1 = white, 0 = empty).

    Attributes
    ----------
    moves
        ``(n, 32)`` squares played, ``-1`` after the game ends. Passes are not
        moves; they show as the same player moving twice in ``to_move``.
    lengths
        ``(n,)`` number of moves in each game.
    boards
        ``(n, 33, 6, 6)`` ``int8`` board before move ``t`` (index 0 is the
        opening position, index ``lengths`` the final one, repeated after it).
    to_move
        ``(n, 33)`` player to move at each prefix, 0 once the game is over.
    legal
        ``(n, 33, 36)`` legal squares for ``to_move`` at each prefix.
    """

    moves: npt.NDArray[np.int64]
    lengths: npt.NDArray[np.int64]
    boards: npt.NDArray[np.int8]
    to_move: npt.NDArray[np.int8]
    legal: npt.NDArray[np.bool_]


def _scan(
    flat: npt.NDArray[np.int8], player: npt.NDArray[np.int8]
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.intp], npt.NDArray[np.bool_]]:
    """Legal squares, opponent run lengths and flipping directions, for every game."""
    rel = flat[:, _RAYS] * player[:, None, None, None]
    run = np.cumprod(rel == -1, axis=-1)
    k = run.sum(-1)
    after = np.take_along_axis(rel, np.minimum(k, BOARD_SIZE - 2)[..., None], axis=-1)[..., 0]
    flips = (k >= 1) & (k < BOARD_SIZE - 1) & (after == 1)
    legal = (flat[:, :_SQUARES] == 0) & flips.any(-1)
    return legal, k, flips


def othello(n: int, seed: int) -> OthelloGames:
    """Play ``n`` games of 6x6 Othello with uniformly random legal moves.

    Standard rules: black moves first from the four centre stones; a move must
    flip at least one line of opponent stones; a player with no legal move
    passes; the game ends when neither player can move. All games are played
    together with vectorized ray scans.

    Parameters
    ----------
    n
        Number of games.
    seed
        Random seed.

    Returns
    -------
    OthelloGames
        Moves, boards, players to move and legal-move masks for every prefix.

    References
    ----------
    Li, K. et al. (2023). Emergent world representations: exploring a sequence
    model trained on a synthetic task. ICLR.

    Examples
    --------
    >>> g = othello(2, seed=0)
    >>> g.moves[0, :4].tolist(), int(g.boards[0, 0].sum())
    ([27, 26, 19, 28], 0)
    """
    _validation.integer(n, "n", 1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    flat = np.zeros((n, _SQUARES + 1), dtype=np.int8)  # the extra cell is the off-board sentinel
    mid = BOARD_SIZE // 2
    for (r, c), v in {
        (mid - 1, mid - 1): -1,
        (mid, mid): -1,
        (mid - 1, mid): 1,
        (mid, mid - 1): 1,
    }.items():
        flat[:, r * BOARD_SIZE + c] = v
    moves = np.full((n, _MAX_MOVES), -1, dtype=np.int64)
    boards = np.empty((n, _MAX_MOVES + 1, BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    to_move = np.zeros((n, _MAX_MOVES + 1), dtype=np.int8)
    legal_all = np.zeros((n, _MAX_MOVES + 1, _SQUARES), dtype=bool)
    rows = np.arange(n)
    player = np.ones(n, dtype=np.int8)
    t = 0
    while True:  # ends by the time the board is full, after at most _MAX_MOVES moves
        legal, k, flips = _scan(flat, player)
        stuck = np.flatnonzero(~legal.any(-1))  # pass: rescan these games for the opponent
        player[stuck] = -player[stuck]
        legal[stuck], k[stuck], flips[stuck] = _scan(flat[stuck], player[stuck])
        active = legal.any(-1)
        player = np.where(active, player, 0).astype(np.int8)
        boards[:, t] = flat[:, :_SQUARES].reshape(n, BOARD_SIZE, BOARD_SIZE)
        to_move[:, t] = player
        legal_all[:, t] = legal
        if not active.any():
            boards[:, t + 1 :] = boards[:, t : t + 1]
            break
        s = np.where(legal, rng.random((n, _SQUARES)), -1.0).argmax(-1)
        moves[active, t] = s[active]
        steps = np.arange(BOARD_SIZE - 1) < k[rows, s][..., None]
        flip = steps & flips[rows, s][..., None] & active[:, None, None]
        game = np.broadcast_to(rows[:, None, None], flip.shape)[flip]
        flat[game, _RAYS[s][flip]] = player[game]
        flat[rows[active], s[active]] = player[active]
        player = -player
        t += 1
    lengths = (moves >= 0).sum(1).astype(np.int64)
    return OthelloGames(
        moves=moves, lengths=lengths, boards=boards, to_move=to_move, legal=legal_all
    )
