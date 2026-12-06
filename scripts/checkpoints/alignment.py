"""Checkpoints for :mod:`generativeaikit.alignment`: the three frozen stages of the pipeline.

Every example starts from these weights instead of retraining them; together they take
about two minutes on an M4. Weights are stored as float32 (PLAN.md D7) and loaded as
float64 by :func:`generativeaikit.alignment.load_policy` and
:func:`generativeaikit.alignment.load_reward_model`.

Slugs
-----
``base``
    :data:`~generativeaikit.alignment.ALIGNMENT_GPT` pretrained for 4000 steps on 20,000 rows
    of :func:`~generativeaikit.alignment.addition_corpus` (40% hinted): mostly direct answers,
    some wrong, a quarter scratchpads.
``sft``
    ``base`` fine-tuned for 300 steps on 1000 ``"mixed"``
    :func:`~generativeaikit.alignment.demonstrations` (Ouyang et al. 2022).
``rm``
    A :class:`~generativeaikit.alignment.RewardModel` started from ``sft`` and trained for 800
    steps on 4096 comparisons of ``sft`` samples by the simulated human.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.alignment import (
    ALIGNMENT_GPT,
    RewardModel,
    addition_corpus,
    addition_prompts,
    collect_preferences,
    demonstrations,
    pretrain,
    train_reward_model,
)


def _f32(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.asarray(v, dtype=np.float32) for k, v in state.items()}


def build(seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Train the base model, the SFT model and the reward model."""
    del seed  # every stage has its own fixed seed, so the examples' numbers are stable
    base = nn.TinyGPT.from_config(ALIGNMENT_GPT, seed=0)
    pretrain(base, addition_corpus(20000, hints=0.4, seed=0), 4000, batch=64, lr=3e-3, seed=0)
    sft = nn.TinyGPT.from_config(ALIGNMENT_GPT, seed=0)
    sft.load_state_dict(base.state_dict())
    demos = demonstrations(addition_prompts(1000, seed=5), "mixed")
    pretrain(sft, demos, 300, batch=32, lr=1e-3, seed=0)
    pairs = collect_preferences(sft, addition_prompts(4096, seed=7), seed=0)
    rm = RewardModel.from_policy(sft)
    train_reward_model(rm, pairs, steps=800, batch=64, lr=1e-3, seed=0)
    return {
        "base": _f32(base.state_dict()),
        "sft": _f32(sft.state_dict()),
        "rm": _f32(rm.state_dict()),
    }
