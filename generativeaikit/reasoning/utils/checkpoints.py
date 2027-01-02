"""The bundled models of the gallery, rebuilt from ``generativeaikit/_checkpoints/reasoning_*.npz``.

``scripts/checkpoints/reasoning.py`` trains them; :data:`MODELS` records each one's
architecture so that :func:`load_model` can rebuild it before loading the weights.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from generativeaikit import _checkpoints, neural
from generativeaikit.reasoning.systems.coconut import LatentLM
from generativeaikit.reasoning.systems.icl import ICLTransformer
from generativeaikit.reasoning.systems.lm import make_lm
from generativeaikit.reasoning.systems.verifiers import ScoreModel

__all__ = ["MODELS", "build_model", "load_model"]

MODELS: dict[str, dict[str, Any]] = {
    "scratch": {"kind": "lm", "context": 48},
    "mixed": {"kind": "lm", "context": 64},
    "bias": {"kind": "lm", "context": 48},
    "parity_direct": {"kind": "lm", "context": 28},
    "parity_cot": {"kind": "lm", "context": 28},
    "icl": {"kind": "icl", "dim": 4, "points": 12, "n_layers": 3},
    "coconut": {"kind": "latent", "context": 40},
    "verifier_outcome": {"kind": "score", "context": 48},
    "verifier_process": {"kind": "score", "context": 48},
    "verifier_rollout": {"kind": "score", "context": 48},
    "filler_none": {"kind": "lm", "context": 14, "n_heads": 2},
    "filler_filler": {"kind": "lm", "context": 14, "n_heads": 2},
    "filler_supervised": {"kind": "lm", "context": 14, "n_heads": 2},
    "filler_steps": {"kind": "lm", "context": 14, "n_heads": 2},
}
"""Architecture of each bundled model, by checkpoint slug."""


def build_model(slug: str, seed: int = 0) -> neural.Module:
    """A freshly initialised model with the architecture of ``slug``.

    Parameters
    ----------
    slug
        A key of :data:`MODELS`.
    seed
        Seed of the initial weights.

    Returns
    -------
    generativeaikit.neural.Module
        An untrained model.

    Raises
    ------
    ValueError
        An unknown slug.

    Examples
    --------
    >>> build_model("parity_cot").config.context
    28
    """
    if slug not in MODELS:
        raise ValueError(f"unknown model {slug!r}; choose from {sorted(MODELS)}")
    spec = dict(MODELS[slug])
    kind = spec.pop("kind")
    if kind == "lm":
        return make_lm(seed=seed, **spec)
    if kind == "icl":
        return ICLTransformer(seed=seed, **spec)
    if kind == "score":
        return ScoreModel(seed=seed, **spec)
    return LatentLM(seed=seed, **spec)


def load_model(slug: str) -> Any:
    """The bundled model ``slug``, weights converted to float64.

    Parameters
    ----------
    slug
        A key of :data:`MODELS`.

    Returns
    -------
    generativeaikit.neural.Module
        The trained model, of the class that ``kind`` in :data:`MODELS` stands for.

    Examples
    --------
    >>> load_model("scratch").config.context
    48
    """
    model = build_model(slug)
    stored = _checkpoints.load(f"reasoning_{slug}")
    model.load_state_dict(
        {k: v.astype(np.float64) for k, v in stored.items() if not k.startswith("__")}
    )
    return model
