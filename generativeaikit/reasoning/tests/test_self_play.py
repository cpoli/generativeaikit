"""PUCT search and self-play on the subtraction game."""

import numpy as np
import pytest

from generativeaikit.reasoning.systems import self_play as P
from generativeaikit.reasoning.systems.search import SubtractionGame

GAME = SubtractionGame(3)


def test_perfect_tables_need_one_simulation():
    policy, value = np.full((14, 3), 1e-3), np.ones(14)
    for s in range(1, 14):
        policy[s, (GAME.winning_move(s) or 1) - 1] = 1.0
        value[s] = 1.0 if GAME.winning_move(s) else -1.0
    for s in (5, 6, 7, 13):
        r = P.puct_search(GAME, s, 1, policy, value)
        assert r.best == GAME.winning_move(s) and r.visits.sum() == 1
        assert np.isclose(r.values[r.best - 1], 1.0, rtol=1e-6)


def test_search_with_uninformed_tables():
    flat, zero = np.full((10, 3), 1 / 3), np.zeros(10)
    r = P.puct_search(GAME, 9, 400, flat, zero)
    assert r.best == 1 and r.visits.sum() == 400
    assert P.puct_search(GAME, 2, 30, flat, zero).moves.tolist() == [1, 2]
    a, b = (P.puct_search(GAME, 9, 20, flat, zero, noise=1.0, seed=s).visits for s in (0, 1))
    assert a.tolist() != b.tolist()


def test_tables_must_cover_the_position():
    with pytest.raises(ValueError, match="cover"):
        P.puct_search(GAME, 9, 5, np.full((9, 3), 1 / 3), np.zeros(10))
    with pytest.raises(ValueError, match="cover"):
        P.puct_search(GAME, 9, 5, np.full((10, 2), 1 / 2), np.zeros(10))


def test_self_play_learns_the_solution():
    h = P.train_self_play(GAME, 9, iterations=5, games=30, seed=0)
    assert h.policy.shape == (6, 10, 3) and h.value.shape == (6, 10)
    assert np.allclose(h.policy.sum(axis=-1), 1.0, rtol=1e-6)
    for s in (5, 6, 7, 9):
        assert h.policy[-1, s].argmax() + 1 == GAME.winning_move(s)
    assert h.value[-1, 8] < 0 < h.value[-1, 7]
