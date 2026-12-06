"""Adversarial networks: a generator and a discriminator trained against each other.

From Schmidhuber's predictability minimization (1992) and Goodfellow et al.'s GAN
(2014) to f-divergences, Wasserstein critics, gradient penalties, spectral
normalization, the Dirac-GAN convergence analysis, conditional and image-to-image
translation, progressive growing, StyleGAN's style modulation, BigGAN's truncation and
VQGAN's adversarial codebooks. Most dynamics run on 2D Gaussian mixtures in seconds;
the image entries use 8x8 and 16x16 synthetic shapes and digits from
:mod:`llmkit.datasets`. Every model trains on :mod:`llmkit.neural`.

>>> from llmkit import adversarial as adv
>>> adv.LOSSES
('minimax', 'nonsaturating', 'wasserstein', 'hinge')
"""

from llmkit.adversarial.core import *  # noqa: F403
from llmkit.adversarial.core import __all__ as _core
from llmkit.adversarial.systems import *  # noqa: F403
from llmkit.adversarial.systems import __all__ as _systems
from llmkit.adversarial.utils import *  # noqa: F403
from llmkit.adversarial.utils import __all__ as _utils

__all__ = [*_core, *_systems, *_utils]
