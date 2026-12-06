"""generativeaikit: language models and generative AI as small NumPy experiments.

Every model is built from scratch in NumPy, trains in seconds on a laptop CPU,
and runs offline on bundled or synthetic data. The models are tiny: they
reproduce each breakthrough's mechanism and qualitative curves, not its scale.

>>> import generativeaikit
>>> generativeaikit.__version__
'0.1.0.dev0'
"""

# isort: off
# Subpackages in the order of the documentation's six categories (PLAN.md, D9).
from generativeaikit import (
    neural,
    ngrams,
    tokens,
    attention,
    recurrent,
    autoencoders,
    adversarial,
    flows,
    diffusion,
    multimodal,
    pretraining,
    scaling,
    alignment,
    decoding,
    efficiency,
    reasoning,
    tools,
    interpretability,
    evaluation,
)

# isort: on
from generativeaikit import datasets
from generativeaikit.constants import DEFAULT_DTYPE, DEFAULT_SEED

__version__ = "0.1.0.dev0"

__all__ = [
    "DEFAULT_DTYPE",
    "DEFAULT_SEED",
    "datasets",
    "neural",
    "ngrams",
    "tokens",
    "attention",
    "recurrent",
    "autoencoders",
    "adversarial",
    "flows",
    "diffusion",
    "multimodal",
    "pretraining",
    "scaling",
    "alignment",
    "decoding",
    "efficiency",
    "reasoning",
    "tools",
    "interpretability",
    "evaluation",
]
