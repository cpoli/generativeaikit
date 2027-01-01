"""Training a policy directly on preferences: DPO, IPO, KTO, ORPO and SimPO on one data path.

Every step scores a minibatch of :class:`~generativeaikit.alignment.PreferencePairs` with
:func:`~generativeaikit.alignment.sequence_logprobs` under the policy (differentiable) and the
frozen reference (detached); the methods differ only in their loss. ORPO and SimPO ignore the
reference and score the average log-probability per token.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.alignment.core.base import PreferenceHistory, PreferencePairs
from generativeaikit.alignment.systems.direct import (
    dpo_loss,
    ipo_loss,
    kto_loss,
    kto_reference_point,
    orpo_loss,
    simpo_loss,
)
from generativeaikit.alignment.systems.rollout import sequence_logprobs

FloatArray = npt.NDArray[np.float64]

__all__ = ["OFFLINE_METHODS", "optimize_preferences"]

OFFLINE_METHODS = ("dpo", "ipo", "kto", "orpo", "simpo")
"""tuple of str: The methods :func:`optimize_preferences` runs."""


def optimize_preferences(
    policy: nn.TinyGPT,
    pairs: PreferencePairs,
    method: str = "dpo",
    beta: float = 0.1,
    steps: int = 100,
    batch: int = 32,
    lr: float = 1e-3,
    reference: nn.TinyGPT | None = None,
    seed: int = 0,
    gamma: float = 0.0,
) -> PreferenceHistory:
    """Optimize ``policy`` in place on ``pairs``; return the loss and margin curves.

    Parameters
    ----------
    policy
        Updated in place; usually the SFT model.
    pairs
        The comparisons. KTO uses them unpaired: every ``chosen`` response is desirable,
        every ``rejected`` one undesirable, and its reference point ``z0`` is the
        detached batch estimate :func:`~generativeaikit.alignment.kto_reference_point`.
    method
        ``"dpo"``, ``"ipo"`` (``beta`` is its ``tau``), ``"kto"``, ``"orpo"`` (``beta`` weighs
        its odds-ratio term) or ``"simpo"`` (``beta`` scales its reward; the paper uses 2 to
        10).
    beta
        The KL coefficient; for ORPO and SimPO, as above.
    steps, batch, lr
        AdamW steps, pairs per step and learning rate.
    reference
        The frozen reference policy; defaults to a copy of ``policy`` at the start.
    seed
        Seed of the minibatches.
    gamma
        SimPO's margin; the other methods ignore it.

    Returns
    -------
    generativeaikit.alignment.core.base.PreferenceHistory
        ``(steps,)`` losses and margins, each measured on its minibatch before the update.

    Raises
    ------
    ValueError
        An unknown ``method`` or a non-positive ``steps`` or ``batch``.
    """
    if method not in OFFLINE_METHODS:
        raise ValueError(f"method must be one of {OFFLINE_METHODS}, not {method!r}")
    for value, name in [(steps, "steps"), (batch, "batch")]:
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, not {value!r}")
    if reference is None:
        reference = nn.TinyGPT.from_config(policy.config)
        reference.load_state_dict(policy.state_dict())
    with nn.no_grad():
        ref_c = sequence_logprobs(reference, pairs.chosen, pairs.chosen_mask).data
        ref_r = sequence_logprobs(reference, pairs.rejected, pairs.rejected_mask).data
    rng = np.random.default_rng(seed)
    opt = nn.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    losses, margins = [], []
    for _ in range(steps):
        i = rng.integers(0, len(pairs), batch)
        opt.zero_grad()
        c = sequence_logprobs(policy, pairs.chosen[i], pairs.chosen_mask[i])
        r = sequence_logprobs(policy, pairs.rejected[i], pairs.rejected_mask[i])
        if method == "dpo":
            loss = dpo_loss(c, r, ref_c[i], ref_r[i], beta)
        elif method == "ipo":
            loss = ipo_loss(c, r, ref_c[i], ref_r[i], beta)
        elif method in ("orpo", "simpo"):
            mean_c = c / pairs.chosen_mask[i].sum(axis=1)
            mean_r = r / pairs.rejected_mask[i].sum(axis=1)
            if method == "orpo":
                loss = orpo_loss(mean_c, mean_r, beta)
            else:
                loss = simpo_loss(mean_c, mean_r, beta, gamma)
        else:
            both = nn.concat([c, r])
            ref = np.concatenate([ref_c[i], ref_r[i]])
            z0 = kto_reference_point(both.data, ref)
            good = np.arange(2 * batch) < batch
            loss = kto_loss(both, ref, good, beta, z0)
        loss.backward()
        nn.clip_grad_norm(policy.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        margins.append(float(np.mean((c.data - ref_c[i]) - (r.data - ref_r[i]))))
    return PreferenceHistory(np.array(losses), np.array(margins))
