"""Adversarial networks: a generator and a discriminator trained against each other.

From Schmidhuber's predictability minimization (1992) and Goodfellow et al.'s GAN
(2014) to f-divergences, Wasserstein critics, gradient penalties, spectral
normalization, the Dirac-GAN convergence analysis, conditional and image-to-image
translation, progressive growing, StyleGAN's style modulation, BigGAN's truncation and
VQGAN's adversarial codebooks, with domain-adversarial training, InfoGAN's codes, BiGAN's
encoder, adversarial imitation learning, the relativistic loss and augmentation for small
datasets. Most dynamics run on 2D Gaussian mixtures in seconds; the image entries use 8x8
and 16x16 synthetic shapes and digits from :mod:`generativeaikit.datasets`.
Every model trains on :mod:`generativeaikit.neural`.

>>> from generativeaikit import adversarial as adv
>>> adv.LOSSES
('minimax', 'nonsaturating', 'wasserstein', 'hinge', 'least_squares', 'relativistic')
"""

from generativeaikit.adversarial.core import *  # noqa: F403
from generativeaikit.adversarial.core import __all__ as _core
from generativeaikit.adversarial.systems import *  # noqa: F403
from generativeaikit.adversarial.systems import __all__ as _systems
from generativeaikit.adversarial.utils import *  # noqa: F403
from generativeaikit.adversarial.utils import __all__ as _utils

__all__ = [*_core, *_systems, *_utils]
