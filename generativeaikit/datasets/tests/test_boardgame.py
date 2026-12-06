import numpy as np
import pytest

from generativeaikit.datasets import OthelloGames, othello

DIRS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


def _flips(board, player, r, c):
    """Naive reference: squares flipped by playing (r, c)."""
    if board[r, c] != 0:
        return []
    out = []
    for dr, dc in DIRS:
        run, i, j = [], r + dr, c + dc
        while 0 <= i < 6 and 0 <= j < 6 and board[i, j] == -player:
            run.append((i, j))
            i, j = i + dr, j + dc
        if run and 0 <= i < 6 and 0 <= j < 6 and board[i, j] == player:
            out += run
    return out


def _legal(board, player):
    return np.array([bool(_flips(board, player, s // 6, s % 6)) for s in range(36)])


def test_games_follow_othello_rules_against_a_naive_reference():
    g = othello(40, seed=0)
    assert isinstance(g, OthelloGames)
    assert g.moves.shape == (40, 32)
    assert g.boards.shape == (40, 33, 6, 6)
    assert g.legal.shape == (40, 33, 36)
    start = np.zeros((6, 6), dtype=np.int8)
    start[2, 2] = start[3, 3] = -1
    start[2, 3] = start[3, 2] = 1
    for i in range(40):
        board, n = g.boards[i, 0].copy(), int(g.lengths[i])
        assert np.array_equal(board, start)
        for t in range(n):
            player = int(g.to_move[i, t])
            assert np.array_equal(g.legal[i, t], _legal(board, player))
            s = int(g.moves[i, t])
            flips = _flips(board, player, s // 6, s % 6)
            assert flips
            board[s // 6, s % 6] = player
            for a, b in flips:
                board[a, b] = player
            assert np.array_equal(g.boards[i, t + 1], board)
            nxt = -player if _legal(board, -player).any() else player
            if _legal(board, nxt).any():
                assert g.to_move[i, t + 1] == nxt
        # game over: nobody can move; padding repeats the final board
        assert not _legal(board, 1).any() and not _legal(board, -1).any()
        assert (g.moves[i, n:] == -1).all()
        assert (g.to_move[i, n:] == 0).all()
        assert (g.boards[i, n:] == board).all()
        assert not g.legal[i, n:].any()


def test_some_games_contain_passes_and_some_end_early():
    g = othello(300, seed=1)
    passes = (g.to_move[:, 1:] == g.to_move[:, :-1]) & (g.to_move[:, 1:] != 0)
    assert passes.any()
    assert (g.lengths < 32).any() and (g.lengths == 32).any()


def test_othello_is_seeded():
    assert np.array_equal(othello(5, seed=3).moves, othello(5, seed=3).moves)
    assert not np.array_equal(othello(5, seed=3).moves, othello(5, seed=4).moves)


def test_othello_rejects_zero_games():
    with pytest.raises(ValueError):
        othello(0, seed=0)
