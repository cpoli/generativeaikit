"""Autoencoders: from Boltzmann machines to masked autoencoders.

Energy-based models with exact partition functions (Boltzmann machines, RBMs, deep belief
nets, Helmholtz machines), deterministic autoencoders (linear = PCA, denoising, sparse coding,
deep, Wasserstein), variational autoencoders (probabilistic PCA, VAE, IWAE, beta-VAE, a sentence
VAE, conditional and ladder VAEs), discrete codes (VQ-VAE, VQ-VAE-2, a transformer prior over the
codes and Gumbel-softmax) and masked autoencoders. See
``docs/source/history/autoencoders_breakthroughs.rst``.
"""

from .core import *  # noqa: F403
from .core import __all__ as _core_all
from .systems import *  # noqa: F403
from .systems import __all__ as _systems_all
from .utils.data import (
    bars,
    bars_and_stripes,
    bars_distribution,
    render_sprites,
    sprites,
    topic_sentences,
)

__all__ = [
    *_core_all,
    *_systems_all,
    "bars",
    "bars_and_stripes",
    "bars_distribution",
    "render_sprites",
    "sprites",
    "topic_sentences",
]
