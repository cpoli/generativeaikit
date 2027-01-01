"""UCT on a subtraction game and tree of thoughts on the game of 24."""

from fractions import Fraction

import numpy as np
import pytest

from generativeaikit.reasoning.systems import search as S


def test_subtraction_game_closed_form():
    g = S.SubtractionGame(3)
    # Positions that are multiples of 4 are lost for the player to move.
    for n in range(1, 20):
        move = g.winning_move(n)
        assert (move is None) == (n % 4 == 0)
        if move is not None:
            assert g.winning_move(n - move) is None
    assert g.moves(1) == [1]


def test_uct_finds_the_winning_move():
    g = S.SubtractionGame(3)
    for n in (5, 6, 7, 10, 11):
        assert S.uct_search(g, n, 400, seed=n).best == g.winning_move(n)
    # One stone: the only move wins at once, a terminal leaf.
    r = S.uct_search(g, 1, 5, seed=0)
    assert r.values.tolist() == [1.0] and r.visits.tolist() == [5]


def test_uct_root_visits_count_each_simulation_once():
    # Transpositions (1 then 2, or 2 then 1) must not add visits to a root child.
    r = S.uct_search(S.SubtractionGame(3), 21, 300, seed=0)
    assert r.visits.sum() == 300


def test_flat_monte_carlo_spreads_visits_evenly():
    r = S.flat_monte_carlo(S.SubtractionGame(3), 9, 30, seed=0)
    assert r.visits.tolist() == [10, 10, 10]
    assert np.all((r.values >= 0) & (r.values <= 1))


def test_flat_monte_carlo_picks_the_highest_win_rate():
    # From 6 stones only taking 2 wins; visits are level, so they cannot choose the move.
    r = S.flat_monte_carlo(S.SubtractionGame(3), 6, 3000, seed=0)
    assert r.best == r.moves[np.argmax(r.values)] == 2


def test_search_curve():
    g = S.SubtractionGame(3)
    curve = S.search_curve(g, [5, 6, 7], [3, 200], seed=0)
    assert set(curve.accuracy) == {"uct", "flat"}
    assert curve.accuracy["uct"][-1] == 1.0
    with pytest.raises(ValueError, match="winning move"):
        S.search_curve(g, [8], [10])


def test_solvable_and_tree_of_thoughts():
    assert S.solvable([3, 3, 8, 8])  # needs a fraction: 8 / (3 - 8 / 3)
    assert not S.solvable([1, 1, 1, 1])
    r = S.tree_of_thoughts([3, 3, 8, 8], breadth=2, noise=0.0, seed=0)
    assert r.solution is not None and r.expanded > 0
    value = eval(r.solution, {}, {})  # the solution string is an arithmetic expression
    assert abs(Fraction(value).limit_denominator() - 24) < 1e-9
    assert S.tree_of_thoughts([1, 1, 1, 1], breadth=3, seed=0).solution is None


def test_random_chains_pass_at_k_is_monotone():
    t = S.random_chains([[4, 7, 8, 8], [1, 1, 1, 1]], [1, 4, 16], seed=0)
    acc = t.accuracy["chain"]
    assert np.all(np.diff(acc) >= 0) and acc.max() <= 0.5
