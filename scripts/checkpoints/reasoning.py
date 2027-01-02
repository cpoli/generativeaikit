"""Checkpoints for :mod:`generativeaikit.reasoning`: the trained models of the gallery.

Each slug is a ``state_dict`` stored as float32 (PLAN.md D7) and rebuilt by
:func:`generativeaikit.reasoning.load_model`, which records the architectures.

Slugs
-----
``scratch``
    3-digit addition with a scratchpad, 3000 steps on 8000 problems (Nye et al. 2021).
``mixed``
    :func:`~generativeaikit.reasoning.cot_corpus` of 2-digit sums, 3000 steps (Wei et al. 2022;
    Kojima et al. 2022).
``bias``
    :func:`~generativeaikit.reasoning.biased_corpus` of 2-digit sums, half of them biased,
    3000 steps (Turpin et al. 2023).
``parity_direct``, ``parity_cot``
    :func:`~generativeaikit.reasoning.train_parity` up to 8 bits, 2000 steps each.
``icl``
    :class:`~generativeaikit.reasoning.ICLTransformer` on 4-dimensional linear regression,
    3000 steps (Garg et al. 2022).
``coconut``
    :class:`~generativeaikit.reasoning.LatentLM` through the curriculum 0, 1, 2 on 2-digit sums,
    800 steps per stage (Hao et al. 2024).
``verifier_outcome``, ``verifier_process``
    :class:`~generativeaikit.reasoning.ScoreModel` started from ``scratch`` and fitted for 1500
    steps to outcome or step labels of 4 samples (temperature 1.5) of each of 2000
    2-digit sums (Cobbe et al. 2021; Lightman et al. 2023).
``filler_none``, ``filler_filler``, ``filler_supervised``, ``filler_steps``
    :func:`~generativeaikit.reasoning.train_filler` on the parallel task, 1500 steps with seed 1
    (Goyal et al. 2023; Pfau et al. 2024).
"""

from __future__ import annotations

import numpy as np

from generativeaikit import neural
from generativeaikit.reasoning import (
    FILLER_STYLES,
    ScoreModel,
    addition,
    biased_corpus,
    build_model,
    cot_corpus,
    examples,
    fit,
    outcome_targets,
    process_targets,
    rollout_targets,
    sample_solutions,
    train_coconut,
    train_filler,
    train_icl,
    train_parity,
    train_scorer,
)


def _f32(model: neural.Module) -> dict[str, np.ndarray]:
    return {k: np.asarray(v, dtype=np.float32) for k, v in model.state_dict().items()}


def _lm(slug: str, prompts: list[str], completions: list[str], steps: int) -> neural.Module:
    model = build_model(slug)
    fit(model, examples(prompts, completions), steps, seed=0)
    return model


def build(seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Train every bundled model."""
    del seed  # each model has its own fixed seed, so the examples' numbers are stable
    problems, worked = addition(8000, 3, "scratchpad", seed=0)
    out = {
        "scratch": _lm("scratch", list(problems), list(worked), 3000),
        "mixed": _lm("mixed", *cot_corpus(8000, 2, seed=0), 3000),
        "bias": _lm("bias", *biased_corpus(8000, 2, rate=0.5, seed=0), 3000),
        "parity_direct": train_parity(8, cot=False, steps=2000, seed=0),
        "parity_cot": train_parity(8, cot=True, steps=2000, seed=0),
    }
    icl = build_model("icl")
    train_icl(icl, 3000, lr=2e-3, seed=0)
    latent = build_model("coconut")
    train_coconut(latent, 2, [0, 1, 2], 800, seed=0)
    out.update(icl=icl, coconut=latent)
    samples = sample_solutions(
        out["scratch"], addition(2000, 2, seed=21)[0], 4, temperature=1.5, seed=1
    )
    targets_by_kind = {
        "outcome": outcome_targets(samples),
        "process": process_targets(samples),
        "rollout": rollout_targets(out["scratch"], samples, n=4, temperature=1.0, seed=0),
    }
    for kind, targets in targets_by_kind.items():
        verifier = ScoreModel.from_generator(out["scratch"])
        train_scorer(verifier, targets, 1500, lr=1e-3, seed=0)
        out[f"verifier_{kind}"] = verifier
    for style in FILLER_STYLES:
        out[f"filler_{style}"] = train_filler("parallel", style, seed=1)
    return {k: _f32(m) for k, m in out.items()}
