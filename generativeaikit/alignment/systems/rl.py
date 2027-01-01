"""One policy-optimization loop for REINFORCE, PPO, GRPO and self-distilled RLVR.

Each iteration samples ``prompts x group`` responses with :func:`~generativeaikit.alignment.sample`,
scores them, builds advantages the way the method prescribes and takes ``epochs``
gradient steps on its loss. The hidden (gold) reward is recorded alongside, never
optimized, so overoptimization can be read off exactly (Gao et al. 2022).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.alignment.core.base import AdditionPrompts, RLHistory
from generativeaikit.alignment.systems.policy_gradient import (
    clip_fraction,
    grpo_advantages,
    grpo_loss,
    kl_penalized_rewards,
    ppo_loss,
    reinforce_loss,
    returns_to_go,
    self_distilled_advantages,
    whiten,
)
from generativeaikit.alignment.systems.rewards import verifiable_reward
from generativeaikit.alignment.systems.rollout import sample, token_logprobs
from generativeaikit.alignment.utils.text import encode

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

__all__ = ["METHODS", "RewardFn", "hint_tokens", "optimize_policy"]

RewardFn = Callable[[Sequence[str], Sequence[str]], "FloatArray"]
"""``reward(responses, problems) -> (n,)`` rewards."""

METHODS = ("reinforce", "ppo", "grpo", "rlsd")
"""tuple of str: The methods :func:`optimize_policy` runs."""


def hint_tokens(prompts: AdditionPrompts, rows: IntArray) -> IntArray:
    """Ids of the hints ``"0052="`` (the reference answers) of the given prompt rows.

    Parameters
    ----------
    prompts
        The prompt pool.
    rows
        ``(B,)`` indices into it; repeats are allowed.

    Returns
    -------
    numpy.ndarray
        ``(B, digits + 2)`` ids, to put in front of the prompt tokens.
    """
    width = (len(prompts.problems[0]) - 2) // 2 + 1
    return encode([f"{int(prompts.c[i]):0{width}d}=" for i in rows])


def optimize_policy(
    policy: nn.TinyGPT,
    prompts: AdditionPrompts,
    reward: RewardFn,
    method: str = "grpo",
    steps: int = 100,
    batch: int = 8,
    group: int = 8,
    max_new: int = 24,
    lr: float = 1e-3,
    beta: float = 0.0,
    clip: float = 0.2,
    epochs: int = 1,
    reference: nn.TinyGPT | None = None,
    gold: RewardFn | None = None,
    lam: float = 0.5,
    lam_steps: int = 50,
    temperature: float = 1.0,
    seed: int = 0,
) -> RLHistory:
    """Optimize ``policy`` in place against ``reward``; return the per-iteration curves.

    Parameters
    ----------
    policy
        Updated in place.
    prompts
        The prompt pool; each iteration draws ``batch`` of them.
    reward
        The optimized reward: a verifier, a reward model or a proxy.
    method
        ``"reinforce"`` (whitened sequence reward), ``"ppo"`` (KL-penalized per-token
        rewards, returns-to-go whitened over the batch, the clipped surrogate),
        ``"grpo"`` (group-normalized advantages) or ``"rlsd"`` (GRPO with the token weights
        of :func:`~generativeaikit.alignment.self_distilled_advantages`, the teacher being the
        policy shown the hint).
    steps, batch, group
        Iterations, prompts per iteration and responses per prompt.
    max_new
        The longest response.
    lr
        AdamW learning rate.
    beta
        KL coefficient against ``reference`` (the reward penalty for PPO, the k3 term
        for GRPO and RLSD); 0 disables it.
    clip, epochs
        PPO and GRPO's ``epsilon`` and the gradient steps per batch.
    reference
        The frozen reference policy; defaults to a copy of ``policy`` at the start.
    gold
        The hidden reward recorded alongside; defaults to
        :func:`~generativeaikit.alignment.verifiable_reward`.
    lam, lam_steps
        RLSD's initial mixing weight, decayed linearly to 0 over ``lam_steps``.
    temperature
        Sampling temperature.
    seed
        Seed of prompt draws and samples.

    Returns
    -------
    generativeaikit.alignment.core.base.RLHistory
        ``(steps,)`` curves, each measured on the responses sampled at that iteration.

    Raises
    ------
    ValueError
        An unknown ``method``, a non-positive ``steps``, ``batch``, ``group`` or ``epochs``, or
        a ``batch`` larger than the number of prompts.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}")
    for value, name in [(steps, "steps"), (batch, "batch"), (group, "group"), (epochs, "epochs")]:
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, not {value!r}")
    if reference is None:
        reference = nn.TinyGPT.from_config(policy.config)
        reference.load_state_dict(policy.state_dict())
    gold = verifiable_reward if gold is None else gold
    rng = np.random.default_rng(seed)
    opt = nn.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    curves: dict[str, list[float]] = {k: [] for k in RLHistory.__dataclass_fields__}
    for step in range(steps):
        rows = np.repeat(rng.choice(len(prompts), batch, replace=False), group)
        roll = sample(policy, prompts.tokens[rows], max_new, rng, temperature)
        problems = [prompts.problems[i] for i in rows]
        r = np.asarray(reward(roll.responses, problems), dtype=np.float64)
        m = roll.mask
        old = roll.logprobs
        with nn.no_grad():
            ref = token_logprobs(reference, roll.tokens).data * m
        adv: FloatArray
        if method == "reinforce":
            adv = whiten(r)
        elif method == "ppo":
            adv = whiten(returns_to_go(kl_penalized_rewards(r, old, ref, m, beta), m), m)
        else:
            adv = grpo_advantages(r, group)
            if method == "rlsd":
                teacher_ids = np.concatenate([hint_tokens(prompts, rows), roll.tokens], axis=1)
                with nn.no_grad():
                    teacher = token_logprobs(policy, teacher_ids).data[:, -m.shape[1] :]
                weight = lam * max(0.0, 1.0 - step / lam_steps)
                adv = self_distilled_advantages(adv, old, teacher * m, m, weight)
        for _ in range(epochs):
            opt.zero_grad()
            logp = token_logprobs(policy, roll.tokens)
            if method == "reinforce":
                loss = reinforce_loss(logp, m, adv)
            elif method == "ppo":
                loss = ppo_loss(logp, old, adv, m, clip)
            else:
                loss = grpo_loss(logp, old, ref, adv, m, clip, beta)
            loss.backward()
            nn.clip_grad_norm(policy.parameters(), 1.0)
            opt.step()
        frac = 0.0
        if method != "reinforce":
            with nn.no_grad():
                now = token_logprobs(policy, roll.tokens).data
            frac = clip_fraction(now, old, adv, m, clip)
        curves["reward"].append(float(r.mean()))
        curves["gold"].append(float(np.mean(gold(roll.responses, problems))))
        curves["kl"].append(float(((old - ref) * m).sum(axis=1).mean()))
        curves["length"].append(float(roll.lengths.mean()))
        curves["accuracy"].append(float(verifiable_reward(roll.responses, problems).mean()))
        curves["clip_fraction"].append(frac)
    return RLHistory(**{k: np.array(v) for k, v in curves.items()})
