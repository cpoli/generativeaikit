"""Pairwise preferences: the Bradley-Terry model, its fit and simulated labellers.

A labeller sees a problem and two responses and says which one it prefers. The simulated
human prefers by Bradley-Terry on the hidden :func:`~generativeaikit.alignment.gold_reward`, so
its labels are noisy but the truth behind them is known exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.alignment.core.base import AdditionPrompts, BradleyTerryFit, PreferencePairs
from generativeaikit.alignment.systems.pipeline import _rows
from generativeaikit.alignment.systems.rewards import gold_reward
from generativeaikit.alignment.systems.rollout import sample

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

__all__ = [
    "Labeller",
    "bradley_terry_probability",
    "collect_preferences",
    "fit_bradley_terry",
    "simulate_comparisons",
    "simulated_human",
    "win_rate",
]

Labeller = Callable[[Sequence[str], Sequence[str], Sequence[str], np.random.Generator], "BoolArray"]
"""``labeller(problems, a, b, rng) -> (n,)`` booleans, true where ``a`` is preferred."""


def bradley_terry_probability(r_a: npt.ArrayLike, r_b: npt.ArrayLike) -> FloatArray:
    r"""``P(a > b) = sigmoid(r_a - r_b)`` (Bradley and Terry 1952).

    Parameters
    ----------
    r_a, r_b
        Rewards (log-strengths) of the two sides; their shapes broadcast.

    Returns
    -------
    numpy.ndarray
        Probabilities that ``a`` is preferred, of the broadcast shape.

    Examples
    --------
    >>> bradley_terry_probability([0.0, np.log(3.0)], [0.0, 0.0]).round(6).tolist()
    [0.5, 0.75]

    References
    ----------
    R. A. Bradley and M. E. Terry, "Rank analysis of incomplete block designs: I. The method
    of paired comparisons", *Biometrika* 39, 324-345, 1952.
    """
    d = np.asarray(r_a, dtype=np.float64) - np.asarray(r_b, dtype=np.float64)
    out: FloatArray = 1.0 / (1.0 + np.exp(-d))
    return out


def simulate_comparisons(scores: npt.ArrayLike, n: int, seed: int = 0) -> FloatArray:
    """Win counts ``wins[i, j]`` of ``n`` random Bradley-Terry duels between items.

    Parameters
    ----------
    scores
        ``(K,)`` log-strengths of the items.
    n
        Number of duels; each pairs two different items drawn uniformly.
    seed
        Seed of the pairs and the outcomes.

    Returns
    -------
    numpy.ndarray
        ``(K, K)`` counts that sum to ``n``; ``wins[i, j]`` is how often ``i`` beat ``j``.

    Raises
    ------
    ValueError
        Fewer than two items, or ``n`` not positive.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or s.size < 2:
        raise ValueError(f"need at least two scores, not shape {s.shape}")
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, not {n!r}")
    rng = np.random.default_rng(seed)
    K = s.size
    i = rng.integers(0, K, n)
    j = (i + rng.integers(1, K, n)) % K
    first = rng.random(n) < bradley_terry_probability(s[i], s[j])
    wins = np.zeros((K, K))
    np.add.at(wins, (np.where(first, i, j), np.where(first, j, i)), 1.0)
    return wins


def fit_bradley_terry(
    wins: npt.ArrayLike, iterations: int = 1000, tol: float = 1e-10
) -> BradleyTerryFit:
    r"""Maximum-likelihood strengths by minorization-maximization (Hunter 2004).

    .. math::

        p_i \leftarrow \frac{W_i}{\sum_{j \ne i} n_{ij} / (p_i + p_j)},

    with ``W_i`` the wins of ``i`` and ``n_ij`` the duels between ``i`` and ``j``; each step
    raises the likelihood. The scores are ``log p`` centred to mean zero.

    Parameters
    ----------
    wins
        ``(K, K)`` counts, ``wins[i, j]`` the times ``i`` beat ``j``.
    iterations
        Largest number of steps.
    tol
        Score change below which to stop.

    Returns
    -------
    generativeaikit.alignment.core.base.BradleyTerryFit
        The scores, their log-likelihood and the steps taken.

    Raises
    ------
    ValueError
        ``wins`` is not square and non-negative, or an item never wins (its MLE is
        :math:`-\infty`).

    Examples
    --------
    >>> fit = fit_bradley_terry([[0, 3], [1, 0]])
    >>> round(fit.probability(0, 1), 6)
    0.75

    References
    ----------
    D. R. Hunter, "MM algorithms for generalized Bradley-Terry models", *Annals of
    Statistics* 32, 384-406, 2004.
    """
    w = np.asarray(wins, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or w.shape[0] < 2 or (w < 0).any():
        raise ValueError(f"wins must be a non-negative (K, K) array, K >= 2, not {w.shape}")
    won = w.sum(axis=1)
    if (won == 0).any():
        raise ValueError("every item needs at least one win for a finite fit")
    games = w + w.T
    p = np.ones(w.shape[0])
    step = 0
    for i in range(1, iterations + 1):
        step = i
        new = won / (games / (p[:, None] + p[None, :])).sum(axis=1)
        new = new / np.exp(np.log(new).mean())
        change = np.abs(np.log(new) - np.log(p)).max()
        p = new
        if change < tol:
            break
    s = np.log(p)
    prob = bradley_terry_probability(s[:, None], s[None, :])
    off = ~np.eye(w.shape[0], dtype=bool)
    ll = float((w[off] * np.log(prob[off])).sum())
    return BradleyTerryFit(s, ll, step)


def simulated_human(temperature: float = 0.05, scale: float = 20.0) -> Labeller:
    """A labeller preferring by Bradley-Terry on :func:`~generativeaikit.alignment.gold_reward`.

    ``P(a > b) = sigmoid((g_a - g_b) / temperature)``; a lower ``temperature`` is a more
    reliable human.

    Parameters
    ----------
    temperature
        Noise of the labels, in units of reward.
    scale
        Scale of :func:`~generativeaikit.alignment.gold_reward`, in units of the answer.

    Returns
    -------
    callable
        A :data:`Labeller` for :func:`collect_preferences`.

    Raises
    ------
    ValueError
        ``temperature`` is not positive.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, not {temperature!r}")

    def label(
        problems: Sequence[str], a: Sequence[str], b: Sequence[str], rng: np.random.Generator
    ) -> BoolArray:
        g_a, g_b = gold_reward(a, problems, scale), gold_reward(b, problems, scale)
        out: BoolArray = rng.random(len(problems)) < bradley_terry_probability(
            g_a / temperature, g_b / temperature
        )
        return out

    return label


def collect_preferences(
    policy: nn.TinyGPT,
    prompts: AdditionPrompts,
    labeller: Labeller | None = None,
    max_new: int = 32,
    temperature: float = 1.0,
    seed: int = 0,
) -> PreferencePairs:
    """Sample two responses per prompt from ``policy`` and have ``labeller`` compare them.

    Parameters
    ----------
    policy
        The model whose responses are compared (the SFT model in InstructGPT).
    prompts
        One comparison per prompt.
    labeller
        Defaults to :func:`simulated_human`.
    max_new, temperature
        Sampling settings.
    seed
        Seed of the samples and the labels.

    Returns
    -------
    generativeaikit.alignment.core.base.PreferencePairs
        One pair per prompt, in prompt order.

    Raises
    ------
    ValueError
        The checks of :func:`~generativeaikit.alignment.sample`.
    """
    labeller = simulated_human() if labeller is None else labeller
    rng = np.random.default_rng(seed)
    both = np.concatenate([prompts.tokens, prompts.tokens])
    roll = sample(policy, both, max_new, rng, temperature)
    n = len(prompts)
    a, b = roll.responses[:n], roll.responses[n:]
    problems = list(prompts.problems)
    first = labeller(problems, a, b, rng)
    chosen = [x if f else y for x, y, f in zip(a, b, first, strict=True)]
    rejected = [y if f else x for x, y, f in zip(a, b, first, strict=True)]
    width = policy.config.context
    c, r = _rows(problems, chosen, width), _rows(problems, rejected, width)
    return PreferencePairs(
        c.tokens,
        r.tokens,
        c.mask,
        r.mask,
        tuple(problems),
        tuple(chosen),
        tuple(rejected),
        gold_reward(chosen, problems),
        gold_reward(rejected, problems),
    )


def win_rate(
    responses: Sequence[str],
    references: Sequence[str],
    problems: Sequence[str],
    labeller: Labeller,
    seed: int = 0,
) -> float:
    """Share of comparisons in which the labeller prefers a response to the reference answer.

    Parameters
    ----------
    responses, references : sequence of str
        The policy's answers and the answers to compare them with, one per problem.
    problems : sequence of str
        The questions.
    labeller
        The judge. Each pair is shown in both orders and the two verdicts are averaged, so a
        judge that favours one position does not favour one side.
    seed
        Seed of the judge's noise.

    Returns
    -------
    float
        0.5 if the two are equally good.

    Examples
    --------
    >>> from generativeaikit.alignment import simulated_human, win_rate
    >>> win_rate(["3.", "3."], ["90.", "90."], ["1+2=", "2+1="], simulated_human())
    1.0
    """
    rng = np.random.default_rng(seed)
    first = np.asarray(labeller(problems, responses, references, rng))
    second = np.asarray(labeller(problems, references, responses, rng))
    return float((first.mean() + 1.0 - second.mean()) / 2)
