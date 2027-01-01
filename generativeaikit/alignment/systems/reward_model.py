"""A learned reward model: a transformer read out at the last response token.

Trained on :class:`~generativeaikit.alignment.PreferencePairs` with the Bradley-Terry likelihood
(Christiano et al. 2017; Ouyang et al. 2022), then used as the optimized *proxy* while
the hidden gold reward measures what it gets wrong.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.alignment.core.base import PreferencePairs
from generativeaikit.alignment.systems.direct import log_sigmoid
from generativeaikit.alignment.systems.pipeline import ALIGNMENT_GPT, _rows
from generativeaikit.alignment.utils.checkpoints import checkpoint_state

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

__all__ = [
    "RewardModel",
    "load_reward_model",
    "preference_loss",
    "reward_accuracy",
    "train_reward_model",
]


class RewardModel(nn.Module):
    """``r(x, y)``: a :class:`~generativeaikit.neural.TinyGPT` body with a scalar head.

    The final hidden state at the last response token goes through ``Linear(d, 1)``;
    InstructGPT starts the body from the SFT model, which :meth:`from_policy` does.

    Parameters
    ----------
    config
        The body's shape.
    seed
        Seed of the body and the head.
    """

    def __init__(self, config: nn.GPTConfig, seed: int = 0) -> None:
        super().__init__()
        self.body = nn.TinyGPT.from_config(config, seed=seed)
        self.value = nn.Linear(config.d_model, 1, rng=np.random.default_rng(seed + 1))

    @classmethod
    def from_policy(cls, policy: nn.TinyGPT, seed: int = 0) -> RewardModel:
        """Build a reward model whose body is a copy of ``policy``.

        Parameters
        ----------
        policy
            The model to copy, usually the SFT policy; it is left unchanged.
        seed
            Seed of the new scalar head.

        Returns
        -------
        generativeaikit.alignment.systems.reward_model.RewardModel
            A reward model of the same configuration.
        """
        rm = cls(policy.config, seed)
        rm.body.load_state_dict(policy.state_dict())
        return rm

    def forward(self, tokens: npt.ArrayLike, mask: npt.ArrayLike) -> nn.Tensor:
        """Rewards of token rows.

        Parameters
        ----------
        tokens
            ``(B, T)`` prompt and response ids.
        mask
            ``(B, T)``, true on response tokens; the last one is where the reward is read.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B,)`` rewards, unbounded and defined up to a constant.

        Raises
        ------
        ValueError
            A row has no response token.
        """
        ids = np.asarray(tokens)
        m = np.asarray(mask, dtype=bool)
        if not m.any(axis=1).all():
            raise ValueError("every row needs at least one response token")
        last = m.shape[1] - 1 - np.argmax(m[:, ::-1], axis=1)
        T = int(last.max()) + 1
        g = self.body
        x = g.tok(ids[:, :T])
        x = x + (g._pos_table[:T] if g.pos is None else g.pos(np.arange(T)))
        for block in g.blocks:
            x = block(x)
        h = g.ln_f(x)
        pick = np.zeros((ids.shape[0], T, 1))
        pick[np.arange(ids.shape[0]), last, 0] = 1.0
        out: nn.Tensor = self.value((h * pick).sum(axis=1)).reshape(-1)
        return out

    def score(self, responses: Sequence[str], problems: Sequence[str]) -> FloatArray:
        """Rewards of text responses; a :data:`~generativeaikit.alignment.systems.rl.RewardFn`.

        Parameters
        ----------
        responses
            The ``n`` response texts.
        problems
            The prompt text of each response, same length as ``responses``.

        Returns
        -------
        numpy.ndarray
            ``(n,)`` rewards, without gradients.

        Raises
        ------
        ValueError
            A prompt and its response do not fit in the context.
        """
        rows = _rows(list(problems), list(responses), self.body.config.context)
        with nn.no_grad():
            out: FloatArray = self(rows.tokens, rows.mask).data
        return out


def preference_loss(rm: RewardModel, pairs: PreferencePairs) -> nn.Tensor:
    r"""The Bradley-Terry negative log-likelihood ``-E log sigmoid(r(y_w) - r(y_l))``.

    Parameters
    ----------
    rm
        The reward model.
    pairs
        The comparisons.

    Returns
    -------
    generativeaikit.neural.Tensor
        Scalar loss, to minimize. It is ``log 2`` when both rewards are equal.

    References
    ----------
    P. Christiano, J. Leike, T. B. Brown, M. Martic, S. Legg and D. Amodei, "Deep
    reinforcement learning from human preferences", *NeurIPS*, 2017, eq. 1.
    """
    margin = rm(pairs.chosen, pairs.chosen_mask) - rm(pairs.rejected, pairs.rejected_mask)
    return -log_sigmoid(margin).mean()


def _subset(pairs: PreferencePairs, idx: IntArray) -> PreferencePairs:
    return PreferencePairs(
        pairs.chosen[idx],
        pairs.rejected[idx],
        pairs.chosen_mask[idx],
        pairs.rejected_mask[idx],
        tuple(pairs.problems[i] for i in idx),
        tuple(pairs.chosen_text[i] for i in idx),
        tuple(pairs.rejected_text[i] for i in idx),
        pairs.chosen_gold[idx],
        pairs.rejected_gold[idx],
    )


def train_reward_model(
    rm: RewardModel,
    pairs: PreferencePairs,
    steps: int = 200,
    batch: int = 32,
    lr: float = 1e-3,
    seed: int = 0,
) -> nn.TrainResult:
    """Fit ``rm`` to ``pairs`` by minibatch AdamW on :func:`preference_loss`.

    Parameters
    ----------
    rm
        Updated in place.
    pairs
        The comparisons.
    steps, batch
        Training steps and pairs per step.
    lr
        AdamW learning rate, constant.
    seed
        Seed of the minibatches.

    Returns
    -------
    generativeaikit.neural.TrainResult
        The loss, learning rate and gradient norm of every step.
    """
    n = len(pairs)

    def draw(rng: np.random.Generator) -> PreferencePairs:
        return _subset(pairs, rng.integers(0, n, batch))

    def loss(m: nn.Module, b: PreferencePairs) -> nn.Tensor:
        return preference_loss(rm, b)

    opt = nn.AdamW(rm.parameters(), lr=lr, weight_decay=0.0)
    return nn.train(rm, draw, loss, opt, steps, seed=seed, clip=1.0)


def reward_accuracy(rm: RewardModel, pairs: PreferencePairs, gold: bool = False) -> float:
    """Fraction of pairs the model ranks the way the labels do (ties count half).

    Parameters
    ----------
    rm
        The reward model.
    pairs
        The comparisons.
    gold
        Compare with the hidden reward instead of the labels.

    Returns
    -------
    float
        A fraction in ``[0, 1]``; 0.5 is chance.
    """
    with nn.no_grad():
        d = rm(pairs.chosen, pairs.chosen_mask).data - rm(pairs.rejected, pairs.rejected_mask).data
    truth = pairs.chosen_gold - pairs.rejected_gold if gold else np.ones_like(d)
    return float(np.mean((1.0 + np.sign(d) * np.sign(truth)) / 2.0))


def load_reward_model() -> RewardModel:
    """The bundled reward model (checkpoint ``rm``) trained on simulated preferences.

    Returns
    -------
    generativeaikit.alignment.systems.reward_model.RewardModel
        A new model with the configuration
        :data:`~generativeaikit.alignment.systems.pipeline.ALIGNMENT_GPT`.

    Examples
    --------
    >>> load_reward_model().score(["[7+5+0=12,0+4+1=5]52."], ["007+045="]).shape
    (1,)
    """
    rm = RewardModel(ALIGNMENT_GPT)
    rm.load_state_dict(checkpoint_state("rm"))
    return rm
