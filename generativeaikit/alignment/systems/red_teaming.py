"""Red teaming with a model: a generator that learns to find another model's failures.

The target answers addition problems. The red team is a policy over problems, rewarded when
the target fails and kept diverse by an entropy bonus, so it reports where the target is
weak and not one unlucky question.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from generativeaikit.alignment.core.base import AdditionPrompts
from generativeaikit.alignment.systems.pipeline import _problem
from generativeaikit.alignment.utils.text import encode

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

__all__ = ["RedTeam", "operand_prompts", "red_team"]


def operand_prompts(a: npt.ArrayLike, b: npt.ArrayLike, digits: int = 3) -> AdditionPrompts:
    """Addition prompts for chosen operands.

    Parameters
    ----------
    a, b : array_like
        Shape (n,). Non-negative integers below ``10 ** digits``.
    digits
        Width the operands are padded to.

    Returns
    -------
    generativeaikit.alignment.core.base.AdditionPrompts
        The prompts, as :func:`~generativeaikit.alignment.addition_prompts` gives them.

    Raises
    ------
    ValueError
        The shapes differ, or an operand has too many digits.

    Examples
    --------
    >>> from generativeaikit.alignment import operand_prompts
    >>> operand_prompts([7, 250], [5, 250]).problems
    ('007+005=', '250+250=')
    """
    x, y = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError(f"need two (n,) arrays, not {x.shape} and {y.shape}")
    if np.any((x < 0) | (y < 0) | (x >= 10**digits) | (y >= 10**digits)):
        raise ValueError(f"operands must have at most {digits} digits")
    problems = tuple(_problem(int(i), int(j), digits) for i, j in zip(x, y, strict=True))
    return AdditionPrompts(x, y, x + y, problems, encode(problems))


@dataclass(frozen=True)
class RedTeam:
    """What :func:`red_team` found.

    Attributes
    ----------
    probabilities : numpy.ndarray
        Shape (2 * digits, 10). The attacker's distribution of each digit: those of ``a``,
        then of ``b``, leading digit first.
    success : numpy.ndarray
        Shape (steps,). Share of each batch on which the target failed.
    entropy : numpy.ndarray
        Shape (steps,). Entropy of the attacker's problems, in nats.
    """

    probabilities: FloatArray
    success: FloatArray
    entropy: FloatArray

    def sample(self, n: int, seed: int = 0) -> AdditionPrompts:
        """Draw ``n`` problems from the trained attacker.

        Parameters
        ----------
        n
            Number of problems.
        seed
            Seed of the draw.

        Returns
        -------
        generativeaikit.alignment.core.base.AdditionPrompts
            The problems.
        """
        d = _draw(self.probabilities, n, np.random.default_rng(seed))
        return _prompts(d)


def _draw(p: FloatArray, n: int, rng: np.random.Generator) -> IntArray:
    u = rng.random((n, len(p), 1))
    out: IntArray = np.minimum((np.cumsum(p, axis=1)[None] < u).sum(axis=2), 9)
    return out


def _prompts(d: IntArray) -> AdditionPrompts:
    k = d.shape[1] // 2
    place = 10 ** np.arange(k - 1, -1, -1)
    return operand_prompts(d[:, :k] @ place, d[:, k:] @ place, k)


def red_team(
    failure: Callable[[AdditionPrompts], npt.ArrayLike],
    digits: int = 3,
    steps: int = 60,
    batch: int = 128,
    lr: float = 0.3,
    entropy: float = 0.02,
    seed: int = 0,
) -> RedTeam:
    r"""Train an attacker by REINFORCE to write problems that a target gets wrong.

    The attacker draws each digit independently from its own categorical distribution
    :math:`p_i`, uniform at first, and climbs

    .. math:: \mathbb{E}_{x \sim p}[\text{failure}(x)] + \eta \sum_i H(p_i) .

    Parameters
    ----------
    failure
        Maps a batch of prompts to one number per prompt, 1 where the target fails.
    digits
        Digits per operand.
    steps, batch, lr
        Updates, problems per update, and learning rate of plain gradient ascent on the
        logits, multiplied by 10 to offset the small gradients of ten-way choices.
    entropy
        Weight :math:`\eta` of the diversity bonus; with 0 the attacker may settle on one
        problem.
    seed
        Seed of the problems.

    Returns
    -------
    RedTeam
        The attacker and its learning curves.

    References
    ----------
    Perez et al., "Red teaming language models with language models" (2022),
    arXiv:2202.03286.

    Examples
    --------
    A target that fails whenever the last digits carry:

    >>> from generativeaikit.alignment import red_team
    >>> found = red_team(lambda p: (p.a % 10 + p.b % 10 > 9).astype(float))
    >>> bool(found.success[:5].mean() < 0.55), bool(found.success[-5:].mean() > 0.9)
    (True, True)
    """
    rng = np.random.default_rng(seed)
    z = np.zeros((2 * digits, 10))
    success, spread = [], []
    for _ in range(steps):
        e = np.exp(z - z.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        d = _draw(p, batch, rng)
        r = np.asarray(failure(_prompts(d)), dtype=np.float64)
        h = -(p * np.log(p)).sum(axis=1)
        onehot = np.eye(10)[d]
        grad = np.einsum("n,nij->ij", r - r.mean(), onehot - p) / batch
        grad -= entropy * p * (np.log(p) + h[:, None])
        z += 10 * lr * grad
        success.append(float(r.mean()))
        spread.append(float(h.sum()))
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return RedTeam(e / e.sum(axis=1, keepdims=True), np.array(success), np.array(spread))
