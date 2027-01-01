"""Reward-ranked fine-tuning: sample, keep the best, and imitate them.

The simplest optimizer for a reward. There is no policy gradient and no second model to
keep in memory: the policy answers each prompt several times, the reward picks the best
answers, and ordinary supervised fine-tuning does the rest.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.alignment.core.base import AdditionPrompts, RLHistory
from generativeaikit.alignment.systems.pipeline import masked_lm_loss
from generativeaikit.alignment.systems.rewards import verifiable_reward
from generativeaikit.alignment.systems.rl import RewardFn
from generativeaikit.alignment.systems.rollout import sample, token_logprobs

IntArray = npt.NDArray[np.int64]

__all__ = ["optimize_ranked", "select_best"]


def select_best(rewards: npt.ArrayLike, group: int, keep: int = 1) -> IntArray:
    """Row numbers of the ``keep`` highest rewards in each consecutive group.

    Parameters
    ----------
    rewards : array_like
        Shape (n * group,). Rewards of the responses, those to one prompt next to each
        other.
    group
        Responses per prompt.
    keep
        How many to keep of each group, best first; ties go to the earlier row.

    Returns
    -------
    numpy.ndarray
        Shape (n * keep,). Indices into ``rewards``.

    Raises
    ------
    ValueError
        The rewards do not split into groups, or ``keep`` is not in ``1..group``.

    Examples
    --------
    >>> from generativeaikit.alignment import select_best
    >>> select_best([0.1, 0.9, 0.5, 0.7, 0.2, 0.3], group=3)
    array([1, 3])
    """
    r = np.asarray(rewards, dtype=np.float64)
    if group < 1 or r.size % group:
        raise ValueError(f"{r.size} rewards do not split into groups of {group}")
    if not 1 <= keep <= group:
        raise ValueError(f"keep must lie in 1..{group}, not {keep!r}")
    order = np.argsort(-r.reshape(-1, group), axis=1, kind="stable")[:, :keep]
    out: IntArray = (order + group * np.arange(len(order))[:, None]).reshape(-1)
    return out


def optimize_ranked(
    policy: nn.TinyGPT,
    prompts: AdditionPrompts,
    reward: RewardFn,
    rounds: int = 10,
    batch: int = 64,
    group: int = 8,
    keep: int = 1,
    epochs: int = 2,
    max_new: int = 32,
    lr: float = 3e-4,
    gold: RewardFn | None = None,
    temperature: float = 1.0,
    seed: int = 0,
) -> RLHistory:
    """Fine-tune ``policy`` in place on its own highest-reward responses (RAFT).

    Each round samples ``group`` responses to each of ``batch`` prompts from the current
    policy, keeps the best ``keep`` of each group by ``reward``, and takes ``epochs`` passes
    of masked cross-entropy over them in minibatches of 32.

    Parameters
    ----------
    policy
        The model to train; it is changed.
    prompts
        The problems; every round draws ``batch`` of them without replacement.
    reward
        Ranks the responses; only the order within a group matters.
    rounds, batch, group, keep, epochs
        Sizes, as above.
    max_new, temperature
        Sampling settings.
    lr
        AdamW learning rate.
    gold
        A second reward to record, not trained on. Defaults to
        :func:`~generativeaikit.alignment.verifiable_reward`.
    seed
        Seed of the prompts, samples and minibatches.

    Returns
    -------
    generativeaikit.alignment.core.base.RLHistory
        One value per round, measured on all samples before the round's update. ``kl`` is to
        the starting policy, and ``clip_fraction`` is zero.

    References
    ----------
    Dong et al., "RAFT: Reward ranked fine-tuning for generative foundation model alignment",
    TMLR (2023), arXiv:2304.06767.

    Examples
    --------
    >>> import generativeaikit
    >>> al = generativeaikit.alignment
    >>> policy, prompts = al.load_policy("sft"), al.addition_prompts(32, seed=1)
    >>> hist = al.optimize_ranked(policy, prompts, al.verifiable_reward, rounds=2, batch=4)
    >>> len(hist), bool(abs(hist.kl[0]) < 1e-9)
    (2, True)
    """
    for value, name in [(rounds, "rounds"), (batch, "batch"), (epochs, "epochs")]:
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, not {value!r}")
    reference = nn.TinyGPT.from_config(policy.config)
    reference.load_state_dict(policy.state_dict())
    gold = verifiable_reward if gold is None else gold
    rng = np.random.default_rng(seed)
    opt = nn.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    curves: dict[str, list[float]] = {k: [] for k in RLHistory.__dataclass_fields__}
    for _ in range(rounds):
        rows = np.repeat(rng.choice(len(prompts), batch, replace=False), group)
        roll = sample(policy, prompts.tokens[rows], max_new, rng, temperature)
        problems = [prompts.problems[i] for i in rows]
        r = np.asarray(reward(roll.responses, problems), dtype=np.float64)
        with nn.no_grad():
            ref = token_logprobs(reference, roll.tokens).data * roll.mask
        best = select_best(r, group, keep)
        for _ in range(epochs):
            order = rng.permutation(best)
            for i in range(0, len(order), 32):
                idx = order[i : i + 32]
                opt.zero_grad()
                masked_lm_loss(policy, roll.tokens[idx], roll.mask[idx]).backward()
                nn.clip_grad_norm(policy.parameters(), 1.0)
                opt.step()
        curves["reward"].append(float(r.mean()))
        curves["gold"].append(float(np.mean(gold(roll.responses, problems))))
        curves["kl"].append(float((roll.logprobs - ref).sum(axis=1).mean()))
        curves["length"].append(float(roll.lengths.mean()))
        curves["accuracy"].append(float(verifiable_reward(roll.responses, problems).mean()))
        curves["clip_fraction"].append(0.0)
    return RLHistory(**{k: np.array(v) for k, v in curves.items()})
