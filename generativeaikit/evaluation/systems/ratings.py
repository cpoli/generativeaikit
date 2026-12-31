"""Elo ratings and Bradley-Terry leaderboards from pairwise votes.

A. E. Elo, *The Rating of Chessplayers, Past and Present* (Arco, 1978).
R. A. Bradley and M. E. Terry, "Rank analysis of incomplete block designs: I. The
method of paired comparisons", *Biometrika* 39(3/4), 324-345 (1952).
D. R. Hunter, "MM algorithms for generalized Bradley-Terry models", *Ann. Stat.*
32(1), 384-406 (2004).
W.-L. Chiang et al., "Chatbot Arena: an open platform for evaluating LLMs by human
preference", *ICML* (2024).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import (
    BootstrapIntervals,
    BradleyTerryFit,
    EloRatings,
    PairwiseVotes,
)
from generativeaikit.evaluation.utils.numerics import sigmoid

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:
    FloatArray = np.ndarray

__all__ = [
    "bootstrap_bradley_terry",
    "bradley_terry",
    "bt_gradient",
    "bt_log_likelihood",
    "elo_ratings",
    "expected_score",
    "simulate_votes",
]


def expected_score(r_a: float, r_b: float, scale: float = 400.0) -> float:
    """Elo's expected score of A against B: :math:`1 / (1 + 10^{(r_B - r_A)/400})`.

    Parameters
    ----------
    r_a : float
        Rating of A.
    r_b : float
        Rating of B.
    scale : float, default 400.0
        Rating gap that means ten-to-one odds.

    Returns
    -------
    float
        The expected score of A, between 0 and 1.

    Examples
    --------
    >>> expected_score(1400, 1000)  # doctest: +ELLIPSIS
    0.909...
    """
    return float(1.0 / (1.0 + 10.0 ** ((r_b - r_a) / scale)))


def simulate_votes(skills: FloatArray, n: int, seed: int) -> PairwiseVotes:
    """Draw ``n`` votes between random distinct pairs, A winning with :math:`\\sigma(s_A - s_B)`.

    Parameters
    ----------
    skills : numpy.ndarray
        ``(n_players,)`` true skills, in logits.
    n : int
        Number of votes.
    seed : int
        Seed of the random generator.

    Returns
    -------
    PairwiseVotes
        The players ``a`` and ``b`` and whether A won, each ``(n,)``.

    Examples
    --------
    >>> votes = simulate_votes(np.array([0.0, 1.0, 2.0]), 5, seed=0)
    >>> bool((votes.a != votes.b).all())
    True
    """
    v.array(skills, "skills", ndim=1, kind="f")
    v.integer(n, "n", 1)
    v.seed(seed)
    if len(skills) < 2:
        raise ValueError("need at least two players")
    rng = np.random.default_rng(seed)
    a = rng.integers(len(skills), size=n)
    b = (a + rng.integers(1, len(skills), size=n)) % len(skills)
    wins = rng.random(n) < sigmoid(skills[a] - skills[b])
    return PairwiseVotes(a.astype(np.int64), b.astype(np.int64), wins, skills.copy())


def _check_votes(votes: PairwiseVotes, n_players: int) -> None:
    v.integer(n_players, "n_players", 2)
    if len(votes.a) and max(int(np.max(votes.a)), int(np.max(votes.b))) >= n_players:
        raise ValueError("a vote names a player outside range(n_players)")


def elo_ratings(
    votes: PairwiseVotes,
    n_players: int,
    k: float = 16.0,
    initial: float = 1000.0,
    scale: float = 400.0,
) -> EloRatings:
    """Online Elo: after each game, :math:`r_A \\leftarrow r_A + K (S_A - E_A)`, and B the opposite.

    The total rating is conserved, and the result depends on the order of the votes.

    Parameters
    ----------
    votes : PairwiseVotes
        Pairwise votes, as from :func:`simulate_votes`.
    n_players : int
        Number of players.
    k : float, default 16.0
        Step size ``K``: the most a rating can move in one game.
    initial : float, default 1000.0
        Starting rating of every player.
    scale : float, default 400.0
        Rating gap that means ten-to-one odds.

    Returns
    -------
    EloRatings
        Final ratings and their history, starting with the initial ones.

    Examples
    --------
    >>> votes = simulate_votes(np.array([0.0, 2.0]), 200, seed=1)
    >>> r = elo_ratings(votes, 2).ratings
    >>> bool(r[1] > r[0] and abs(r.sum() - 2000) < 1e-9)
    True
    """
    _check_votes(votes, n_players)
    v.positive(k, "k")
    r = np.full(n_players, float(initial))
    history = np.empty((len(votes.a) + 1, n_players))
    history[0] = r
    for t, (a, b, win) in enumerate(zip(votes.a, votes.b, votes.a_wins, strict=True)):
        delta = k * (float(win) - expected_score(r[a], r[b], scale))
        r[a] += delta
        r[b] -= delta
        history[t + 1] = r
    return EloRatings(r.copy(), history, float(k))


def bt_log_likelihood(scores: FloatArray, votes: PairwiseVotes) -> float:
    """:math:`\\sum_t \\log \\sigma(\\pm(s_{a_t} - s_{b_t}))`, the sign set by the winner.

    Parameters
    ----------
    scores : numpy.ndarray
        ``(n_players,)`` strengths, in logits.
    votes : PairwiseVotes
        Pairwise votes, as from :func:`simulate_votes`.

    Returns
    -------
    float
        The log-likelihood, in nats.
    """
    d = scores[votes.a] - scores[votes.b]
    sign = np.where(votes.a_wins, 1.0, -1.0)
    return float(np.log(sigmoid(sign * d)).sum())


def bt_gradient(scores: FloatArray, votes: PairwiseVotes) -> FloatArray:
    """Hand-written gradient of :func:`bt_log_likelihood`: wins minus expected wins.

    Parameters
    ----------
    scores : numpy.ndarray
        ``(n_players,)`` strengths, in logits.
    votes : PairwiseVotes
        Pairwise votes, as from :func:`simulate_votes`.

    Returns
    -------
    numpy.ndarray
        ``(n_players,)`` derivatives.
    """
    resid = votes.a_wins.astype(np.float64) - sigmoid(scores[votes.a] - scores[votes.b])
    g = np.zeros_like(scores)
    np.add.at(g, votes.a, resid)
    np.add.at(g, votes.b, -resid)
    return g


def bradley_terry(
    votes: PairwiseVotes, n_players: int, iterations: int = 1000, tol: float = 1e-10
) -> BradleyTerryFit:
    """Maximum-likelihood Bradley-Terry strengths by Hunter's MM iteration.

    With :math:`\\pi_i = e^{s_i}`, :math:`W_i` the wins of player :math:`i` and
    :math:`n_{ij}` the games between :math:`i` and :math:`j`,

    .. math::

       \\pi_i \\leftarrow \\frac{W_i}{\\sum_{j \\ne i} n_{ij} / (\\pi_i + \\pi_j)},

    which never decreases the likelihood. Scores are centred to mean zero.

    Parameters
    ----------
    votes : PairwiseVotes
        Pairwise votes, as from :func:`simulate_votes`.
    n_players : int
        Number of players.
    iterations : int, default 1000
        Largest number of iterations.
    tol : float, default 1e-10
        Stop once an iteration raises the log-likelihood by less than this.

    Returns
    -------
    BradleyTerryFit
        The scores ``(n_players,)``, in logits, and the log-likelihood along the way.

    Raises
    ------
    ValueError
        A player has no win or no loss, so the MLE is at infinity.

    Examples
    --------
    >>> votes = simulate_votes(np.array([-1.0, 0.0, 1.0]), 3000, seed=0)
    >>> (bradley_terry(votes, 3).scores.round(1) + 0.0).tolist()
    [-1.0, 0.0, 1.0]
    """
    _check_votes(votes, n_players)
    v.integer(iterations, "iterations", 1)
    winner = np.where(votes.a_wins, votes.a, votes.b)
    loser = np.where(votes.a_wins, votes.b, votes.a)
    W = np.bincount(winner, minlength=n_players).astype(np.float64)
    L = np.bincount(loser, minlength=n_players)
    if (W == 0).any() or (L == 0).any():
        raise ValueError("every player needs at least one win and one loss")
    games = np.zeros((n_players, n_players))
    np.add.at(games, (votes.a, votes.b), 1.0)
    games = games + games.T
    pi = np.ones(n_players)
    ll = [bt_log_likelihood(np.log(pi), votes)]
    it = 0
    for it in range(1, iterations + 1):  # noqa: B007
        denom = (games / (pi[:, None] + pi[None, :])).sum(1)
        pi = W / denom
        pi = pi / np.exp(np.log(pi).mean())
        ll.append(bt_log_likelihood(np.log(pi), votes))
        if ll[-1] - ll[-2] < tol:
            break
    return BradleyTerryFit(np.log(pi), np.array(ll), it)


def bootstrap_bradley_terry(
    votes: PairwiseVotes, n_players: int, rounds: int, seed: int, level: float = 0.95
) -> BootstrapIntervals:
    """Percentile intervals from refitting on votes resampled with replacement.

    Chatbot Arena reports its leaderboard with intervals of this kind.

    Parameters
    ----------
    votes : PairwiseVotes
        Pairwise votes, as from :func:`simulate_votes`.
    n_players : int
        Number of players.
    rounds : int
        Number of resamples.
    seed : int
        Seed of the random generator.
    level : float, default 0.95
        Coverage of the intervals.

    Returns
    -------
    BootstrapIntervals
        Lower and upper ends, ``(n_players,)``, and the score of every resample.

    Raises
    ------
    ValueError
        A resample leaves some player without a win or without a loss.
    """
    v.integer(rounds, "rounds", 1)
    v.seed(seed)
    v.probability(level, "level")
    rng = np.random.default_rng(seed)
    samples = np.empty((rounds, n_players))
    for r in range(rounds):
        idx = rng.integers(len(votes.a), size=len(votes.a))
        boot = PairwiseVotes(votes.a[idx], votes.b[idx], votes.a_wins[idx], votes.skills)
        samples[r] = bradley_terry(boot, n_players).scores
    tail = (1 - level) / 2 * 100
    lower, upper = np.percentile(samples, [tail, 100 - tail], axis=0)
    return BootstrapIntervals(lower, upper, samples, float(level))
