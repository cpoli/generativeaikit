"""Search at decision time: UCT on a subtraction game and tree of thoughts on the game of 24.

* UCT (Kocsis & Szepesvári 2006) grows a game tree by choosing, at each node, the child
  that maximises ``mean reward + c sqrt(ln N / n)`` (UCB1), then plays randomly to the
  end and backs the result up. It is the search later combined with learned policies and
  values in AlphaGo and in reasoning-time search over language-model steps.
* Tree of thoughts (Yao et al. 2023) keeps the ``breadth`` most promising partial
  solutions at each depth, as rated by a value function, instead of committing to one
  chain of thought.

The subtraction game has a closed form: with moves 1 to ``m`` and the last stone
winning, the player to move loses exactly when ``stones % (m + 1) == 0``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

import numpy as np

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.reasoning.core.base import (
    AccuracyTable,
    SearchCurve,
    TreeSearchResult,
    UCTResult,
)

__all__ = [
    "SubtractionGame",
    "flat_monte_carlo",
    "random_chains",
    "search_curve",
    "solvable",
    "tree_of_thoughts",
    "uct_search",
]


@dataclass(frozen=True)
class SubtractionGame:
    """Take 1 to ``max_take`` stones; whoever takes the last stone wins.

    Attributes
    ----------
    max_take
        Most stones per move.

    Examples
    --------
    >>> g = SubtractionGame(3)
    >>> g.moves(2), g.winning_move(9), g.winning_move(8)
    ([1, 2], 1, None)
    """

    max_take: int = 3

    def moves(self, stones: int) -> list[int]:
        """Legal moves from ``stones``.

        Parameters
        ----------
        stones
            Stones left.

        Returns
        -------
        list of int
            1 up to ``max_take`` or ``stones``, whichever is smaller; empty at 0.
        """
        return list(range(1, min(self.max_take, stones) + 1))

    def winning_move(self, stones: int) -> int | None:
        """The move to a losing position, or ``None`` when every move loses.

        Parameters
        ----------
        stones
            Stones left.

        Returns
        -------
        int or None
            ``stones % (max_take + 1)``, the only winning move, or ``None`` when that is 0.
        """
        r = stones % (self.max_take + 1)
        return r or None


def _rollout(game: SubtractionGame, stones: int, rng: np.random.Generator) -> float:
    """1 if the player to move at ``stones`` wins a uniformly random playout."""
    turn = 0
    while stones:
        stones -= int(rng.integers(1, min(game.max_take, stones) + 1))
        turn ^= 1
    return float(turn == 1)


def _result(
    moves: list[int], visits: list[int], wins: list[float], by_value: bool = False
) -> UCTResult:
    v = np.array(visits)
    values = np.array(wins) / np.maximum(v, 1)
    return UCTResult(
        moves=np.array(moves),
        visits=v,
        values=values,
        best=int(moves[int(np.argmax(values if by_value else v))]),
    )


def flat_monte_carlo(
    game: SubtractionGame, stones: int, simulations: int, seed: int = DEFAULT_SEED
) -> UCTResult:
    """Spread random playouts evenly over the root moves, with no tree.

    Parameters
    ----------
    game
        The game rules.
    stones
        Stones left for the player to move.
    simulations
        Total playouts, dealt to the moves in turn.
    seed
        Seed of the playouts.

    Returns
    -------
    UCTResult
        Visits and win rate per move. Visits are level, so ``best`` is the move with the
        highest win rate (the first of them on a tie).

    Examples
    --------
    >>> flat_monte_carlo(SubtractionGame(3), 1, 4, seed=0).values.tolist()
    [1.0]
    """
    _validation.integer(stones, "stones", 1)
    _validation.integer(simulations, "simulations", 1)
    rng = np.random.default_rng(seed)
    moves = game.moves(stones)
    visits, wins = [0] * len(moves), [0.0] * len(moves)
    for s in range(simulations):
        i = s % len(moves)
        visits[i] += 1
        wins[i] += 1.0 - _rollout(game, stones - moves[i], rng)
    return _result(moves, visits, wins, by_value=True)


def uct_search(
    game: SubtractionGame,
    stones: int,
    simulations: int,
    c: float = math.sqrt(2),
    seed: int = DEFAULT_SEED,
) -> UCTResult:
    """Monte Carlo tree search with UCB1 selection (Kocsis & Szepesvári 2006).

    Each simulation descends the tree by UCB1, adds one node, plays randomly to the end
    and backs up the win for each player in turn.

    Parameters
    ----------
    game
        The game rules.
    stones
        Stones left for the player to move.
    simulations
        Number of simulations, each adding at most one node.
    c
        Exploration constant of UCB1; larger values spread the visits.
    seed
        Seed of the playouts.

    Returns
    -------
    UCTResult
        Visits and win rate per root move, and the most visited move.

    Examples
    --------
    >>> uct_search(SubtractionGame(3), 9, 300, seed=0).best
    1
    """
    _validation.integer(stones, "stones", 1)
    _validation.integer(simulations, "simulations", 1)
    rng = np.random.default_rng(seed)
    # statistics are keyed by the path from the root, so the search is a tree, not a DAG
    N: dict[tuple[int, ...], int] = {}
    W: dict[tuple[int, ...], float] = {}

    def value(node: tuple[int, ...]) -> float:
        """Win rate for the player who moved into ``node``."""
        return W[node] / N[node]

    for _ in range(simulations):
        path: list[tuple[int, ...]] = []
        node: tuple[int, ...] = (stones,)
        while node[-1]:
            children = [(*node, node[-1] - m) for m in game.moves(node[-1])]
            fresh = [s for s in children if s not in N]
            if fresh:
                path.append(fresh[0])
                break
            log_n = math.log(sum(N[s] for s in children))
            node = max(children, key=lambda s: value(s) + c * math.sqrt(log_n / N[s]))
            path.append(node)
        leaf = path[-1][-1]
        reward = 1.0 - _rollout(game, leaf, rng) if leaf else 1.0
        for s in reversed(path):
            N[s] = N.get(s, 0) + 1
            W[s] = W.get(s, 0.0) + reward
            reward = 1.0 - reward
    moves = game.moves(stones)
    return _result(
        moves,
        [N.get((stones, stones - m), 0) for m in moves],
        [W.get((stones, stones - m), 0.0) for m in moves],
    )


def search_curve(
    game: SubtractionGame,
    positions: Sequence[int],
    budgets: Sequence[int],
    seed: int = DEFAULT_SEED,
) -> SearchCurve:
    """Fraction of winning ``positions`` where each search picks the winning move.

    Parameters
    ----------
    game
        The game rules.
    positions
        Stone counts to play from, each with a winning move.
    budgets
        Simulations per decision.
    seed
        Seed of the playouts; position ``i`` uses ``seed + i``.

    Returns
    -------
    SearchCurve
        Accuracy per budget, under the names ``"uct"`` and ``"flat"``.

    Raises
    ------
    ValueError
        A position has no winning move.
    """
    if any(game.winning_move(p) is None for p in positions):
        raise ValueError("every position must have a winning move")
    acc: dict[str, list[float]] = {"uct": [], "flat": []}
    for b in budgets:
        for name, fn in (("uct", uct_search), ("flat", flat_monte_carlo)):
            hits = [
                fn(game, p, b, seed=seed + i).best == game.winning_move(p)
                for i, p in enumerate(positions)
            ]
            acc[name].append(float(np.mean(hits)))
    return SearchCurve(np.array(budgets), {k: np.array(v) for k, v in acc.items()})


_State = tuple[tuple[Fraction, str], ...]


def _children(state: _State) -> list[_State]:
    out = []
    for i, j in itertools.combinations(range(len(state)), 2):
        (a, ea), (b, eb) = state[i], state[j]
        rest = tuple(s for k, s in enumerate(state) if k not in (i, j))
        options = [(a + b, f"({ea}+{eb})"), (a * b, f"({ea}*{eb})"), (a - b, f"({ea}-{eb})")]
        options += [(b - a, f"({eb}-{ea})")]
        if b:
            options.append((a / b, f"({ea}/{eb})"))
        if a:
            options.append((b / a, f"({eb}/{ea})"))
        out += [tuple(sorted((*rest, o))) for o in options]
    return out


@cache
def _solvable(values: tuple[Fraction, ...], target: Fraction) -> bool:
    if len(values) == 1:
        return values[0] == target
    state = tuple((v, "") for v in values)
    return any(_solvable(tuple(v for v, _ in c), target) for c in _children(state))


def solvable(numbers: Sequence[int], target: int = 24) -> bool:
    """Whether ``+ - * /`` combine every number exactly once into ``target``.

    Parameters
    ----------
    numbers
        The integers to combine, in any order.
    target
        The value to reach.

    Returns
    -------
    bool
        The exact answer, from an exhaustive search in rational arithmetic.

    Examples
    --------
    >>> solvable([4, 7, 8, 8]), solvable([1, 1, 1, 1])
    (True, False)
    """
    return _solvable(tuple(sorted(Fraction(n) for n in numbers)), Fraction(target))


def _start(numbers: Sequence[int]) -> _State:
    return tuple(sorted((Fraction(n), str(n)) for n in numbers))


def tree_of_thoughts(
    numbers: Sequence[int],
    breadth: int = 5,
    noise: float = 0.2,
    target: int = 24,
    seed: int = DEFAULT_SEED,
) -> TreeSearchResult:
    """Breadth-first tree of thoughts for the game of 24 (Yao et al. 2023).

    A thought combines two of the remaining numbers. At each depth every child of the
    kept states is rated by a simulated evaluator, the exact :func:`solvable` verdict
    flipped with probability ``noise`` (a language model's "sure/impossible" judgement is
    imperfect), and the ``breadth`` best are kept.

    Parameters
    ----------
    numbers
        The integers to combine.
    breadth
        States kept at each depth.
    noise
        Probability that the evaluator's verdict on a state is flipped.
    target
        The value to reach.
    seed
        Seed of the evaluator's errors and of the order of equally rated states.

    Returns
    -------
    TreeSearchResult
        The expression found, if any, and the number of states rated.

    Examples
    --------
    >>> tree_of_thoughts([4, 7, 8, 8], breadth=3, noise=0.0, seed=0).solution
    '4*(7-(8/8))'
    """
    _validation.integer(breadth, "breadth", 1)
    _validation.probability(noise, "noise")
    rng = np.random.default_rng(seed)
    goal = Fraction(target)
    frontier = [_start(numbers)]
    expanded = 0
    while len(frontier[0]) > 1:
        children = list(dict.fromkeys(c for s in frontier for c in _children(s)))
        expanded += len(children)
        truth = np.array([_solvable(tuple(v for v, _ in c), goal) for c in children])
        rated = truth ^ (rng.random(len(children)) < noise)
        order = np.lexsort((rng.random(len(children)), -rated.astype(int)))
        frontier = [children[i] for i in order[:breadth]]
    for state in frontier:
        if state[0][0] == goal:
            return TreeSearchResult(state[0][1][1:-1], expanded)
    return TreeSearchResult(None, expanded)


def random_chains(
    puzzles: Sequence[Sequence[int]],
    samples: Sequence[int],
    target: int = 24,
    seed: int = DEFAULT_SEED,
) -> AccuracyTable:
    """Success of ``k`` independent random chains of thought per puzzle (pass@k).

    Each chain picks a uniformly random thought at every step, the left-to-right decoding
    that tree of thoughts replaces.

    Parameters
    ----------
    puzzles
        The integers of each puzzle.
    samples
        Numbers of chains ``k`` to report; the largest sets how many are drawn.
    target
        The value to reach.
    seed
        Seed of the random choices.

    Returns
    -------
    AccuracyTable
        Fraction of puzzles solved by any of the first ``k`` chains, under the name
        ``"chain"``.
    """
    rng = np.random.default_rng(seed)
    goal = Fraction(target)
    k_max = max(samples)
    hits = np.zeros((len(puzzles), k_max), dtype=bool)
    for i, numbers in enumerate(puzzles):
        for j in range(k_max):
            state = _start(numbers)
            while len(state) > 1:
                options = _children(state)
                state = options[int(rng.integers(len(options)))]
            hits[i, j] = state[0][0] == goal
    acc = [float(hits[:, :k].any(axis=1).mean()) for k in samples]
    return AccuracyTable(np.array(samples), {"chain": np.array(acc)})
