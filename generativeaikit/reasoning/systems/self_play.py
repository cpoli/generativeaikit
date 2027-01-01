"""AlphaZero on the subtraction game: search guided by a policy and value it teaches itself.

AlphaGo Zero and AlphaZero (Silver et al. 2017) replace the random playouts of UCT by a
learned value, and steer the tree with a learned policy through the PUCT rule
``Q + c P sqrt(N) / (1 + n)``. Search improves on the policy, self-play games record the
improved moves and the winner, and both tables move towards that record. Here the
policy and the value are tables over positions rather than a network, which is enough
for a game with one number for its state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.reasoning.core.base import SelfPlayHistory, UCTResult
from generativeaikit.reasoning.systems.search import SubtractionGame

__all__ = ["puct_search", "train_self_play"]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = np.ndarray


def puct_search(
    game: SubtractionGame,
    stones: int,
    simulations: int,
    policy: FloatArray,
    value: FloatArray,
    c: float = 1.5,
    noise: float = 0.0,
    seed: int = DEFAULT_SEED,
) -> UCTResult:
    """Tree search with prior probabilities and leaf values in place of random playouts.

    Parameters
    ----------
    game
        The game rules.
    stones
        Stones left for the player to move.
    simulations
        Walks down the tree, each adding one visit to one root move.
    policy
        ``(S + 1, M)`` prior probability of taking ``m + 1`` stones from each position, with
        ``S`` at least ``stones`` and ``M`` the game's ``max_take``.
    value
        ``(S + 1,)`` expected result for the player to move, from -1 to 1.
    c
        Weight of the exploration term.
    noise
        Share of uniform Dirichlet noise mixed into the root priors, 0 to 1.
    seed
        Seed of the noise; the search is otherwise deterministic.

    Returns
    -------
    UCTResult
        Visits and mean result (-1 to 1) of each root move; ``best`` is the most visited.

    Raises
    ------
    ValueError
        Tables that do not cover the position.

    References
    ----------
    Silver, D. et al. (2017). Mastering the game of Go without human knowledge.
    Nature 550, 354-359.

    Examples
    --------
    >>> flat = np.full((6, 3), 1 / 3)
    >>> puct_search(SubtractionGame(3), 5, 200, flat, np.zeros(6)).best
    1
    """
    _validation.integer(stones, "stones", 1)
    _validation.integer(simulations, "simulations", 1)
    _validation.probability(noise, "noise")
    if len(policy) <= stones or len(value) <= stones or policy.shape[1] != game.max_take:
        raise ValueError(f"policy and value must cover positions 0 to {stones}")
    prior = policy[stones, : len(game.moves(stones))]
    prior = prior / prior.sum()
    if noise:
        rng = np.random.default_rng(seed)
        prior = (1 - noise) * prior + noise * rng.dirichlet(np.ones(len(prior)))
    # Statistics are keyed by position; stones only fall, so a walk meets each one once.
    priors = {stones: prior}
    visits = {stones: np.zeros(len(prior))}
    totals = {stones: np.zeros(len(prior))}
    for _ in range(simulations):
        s, path = stones, []
        while s in visits:
            n = visits[s]
            score = totals[s] / np.maximum(n, 1)
            score = score + c * priors[s] * np.sqrt(max(n.sum(), 1)) / (1 + n)
            i = int(np.argmax(score))
            path.append((s, i))
            s -= i + 1
        if s == 0:
            result = -1.0  # the other player took the last stone
        else:
            result = float(value[s])
            p = policy[s, : len(game.moves(s))]
            priors[s] = p / p.sum()
            visits[s], totals[s] = np.zeros(len(p)), np.zeros(len(p))
        for s, i in reversed(path):
            result = -result
            visits[s][i] += 1
            totals[s][i] += result
    n = visits[stones]
    return UCTResult(
        moves=np.array(game.moves(stones)),
        visits=n.astype(np.int64),
        values=totals[stones] / np.maximum(n, 1),
        best=int(np.argmax(n)) + 1,
    )


def train_self_play(
    game: SubtractionGame,
    max_stones: int,
    iterations: int,
    games: int = 40,
    simulations: int = 16,
    lr: float = 0.2,
    seed: int = DEFAULT_SEED,
) -> SelfPlayHistory:
    """Learn a policy and a value from games the search plays against itself.

    Each game starts from a random position. Moves are drawn in proportion to the visits
    of :func:`puct_search`; afterwards the policy of every position met moves towards its
    visit shares and the value towards the final result. No winning move is ever shown.

    Parameters
    ----------
    game
        The game rules.
    max_stones
        Largest starting position.
    iterations
        Number of recorded training rounds.
    games
        Self-play games per iteration.
    simulations
        Search budget per move.
    lr
        Step size of both table updates, 0 to 1.
    seed
        Seed of the starts, the noise and the moves.

    Returns
    -------
    SelfPlayHistory
        The tables before training and after each iteration.

    References
    ----------
    Silver, D. et al. (2018). A general reinforcement learning algorithm that masters
    chess, shogi, and Go through self-play. Science 362, 1140-1144.

    Examples
    --------
    >>> h = train_self_play(SubtractionGame(3), 9, iterations=3, seed=0)
    >>> int(h.policy[-1, 9].argmax()) + 1
    1
    """
    _validation.integer(max_stones, "max_stones", 1)
    _validation.integer(iterations, "iterations", 1)
    _validation.integer(games, "games", 1)
    _validation.probability(lr, "lr")
    rng = np.random.default_rng(seed)
    policy = np.full((max_stones + 1, game.max_take), 1 / game.max_take)
    value = np.zeros(max_stones + 1)
    policies, values = [policy.copy()], [value.copy()]
    for _ in range(iterations):
        for _ in range(games):
            s, record = int(rng.integers(1, max_stones + 1)), []
            while s:
                r = puct_search(
                    game, s, simulations, policy, value, noise=0.25, seed=int(rng.integers(2**31))
                )
                share = np.zeros(game.max_take)
                share[r.moves - 1] = r.visits / r.visits.sum()
                record.append((s, share))
                s -= int(rng.choice(game.max_take, p=share)) + 1
            result = 1.0  # the player who moved last won
            for s, share in reversed(record):
                policy[s] += lr * (share - policy[s])
                value[s] += lr * (result - value[s])
                result = -result
        policies.append(policy.copy())
        values.append(value.copy())
    return SelfPlayHistory(policy=np.stack(policies), value=np.stack(values))
