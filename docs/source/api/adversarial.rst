generativeaikit.adversarial
===========================

.. include:: /_generated/nav/adversarial.rst

.. automodule:: generativeaikit.adversarial
   :no-members:

Every public name in ``core.base``, ``systems`` and ``utils`` is re-exported as
``generativeaikit.adversarial.<name>``; for example ``generativeaikit.adversarial.train_gan`` is
:func:`generativeaikit.adversarial.systems.gan.train_gan`, the training loop that every
2D and image GAN in the gallery shares. Runs return frozen results such as
:class:`~generativeaikit.adversarial.core.base.GANResult`, and mode coverage on the 2D
mixtures is a :class:`~generativeaikit.adversarial.core.base.ModeCoverage`. Plots live in
:mod:`generativeaikit.adversarial.visualizers.plots`, which ``import generativeaikit`` does not
load. The history behind each module is in
:doc:`/history/adversarial_breakthroughs`.

Core types
----------

.. automodule:: generativeaikit.adversarial.core.base
   :members:

Predictability minimization
---------------------------

.. automodule:: generativeaikit.adversarial.systems.predictability
   :members:

The GAN game, conditioning and training
---------------------------------------

.. automodule:: generativeaikit.adversarial.systems.gan
   :members:

Adversarial losses
------------------

.. automodule:: generativeaikit.adversarial.systems.losses
   :members:

f-divergences and the Wasserstein distance
------------------------------------------

.. automodule:: generativeaikit.adversarial.systems.divergences
   :members:

Generators, critics, penalties and spectral normalization
---------------------------------------------------------

.. automodule:: generativeaikit.adversarial.systems.networks
   :members:

Feature matching and minibatch discrimination
---------------------------------------------

.. automodule:: generativeaikit.adversarial.systems.feature_matching
   :members:

Domain-adversarial training
---------------------------

.. automodule:: generativeaikit.adversarial.systems.domain
   :members:

InfoGAN
-------

.. automodule:: generativeaikit.adversarial.systems.infogan
   :members:

Adversarial imitation learning
------------------------------

.. automodule:: generativeaikit.adversarial.systems.imitation
   :members:

BiGAN and adversarially learned inference
-----------------------------------------

.. automodule:: generativeaikit.adversarial.systems.bigan
   :members:

Unrolled GANs
-------------

.. automodule:: generativeaikit.adversarial.systems.unrolled
   :members:

Two-player games: Dirac-GAN, TTUR, extragradient and optimism
-------------------------------------------------------------

.. automodule:: generativeaikit.adversarial.systems.games
   :members:

Projection discriminator and self-attention
-------------------------------------------

.. automodule:: generativeaikit.adversarial.systems.projection
   :members:

pix2pix and CycleGAN
--------------------

.. automodule:: generativeaikit.adversarial.systems.translation
   :members:

Progressive growing
-------------------

.. automodule:: generativeaikit.adversarial.systems.progressive
   :members:

Style-based generators
----------------------

.. automodule:: generativeaikit.adversarial.systems.stylegan
   :members:

StyleGAN2
---------

.. automodule:: generativeaikit.adversarial.systems.stylegan2
   :members:

Truncation
----------

.. automodule:: generativeaikit.adversarial.systems.truncation
   :members:

Augmentation: DiffAugment and ADA
---------------------------------

.. automodule:: generativeaikit.adversarial.systems.augmentation
   :members:

VQGAN
-----

.. automodule:: generativeaikit.adversarial.systems.vqgan
   :members:

Utilities: mixtures, mode coverage and synthetic codes
------------------------------------------------------

.. automodule:: generativeaikit.adversarial.utils
   :members:

Visualizers
-----------

.. automodule:: generativeaikit.adversarial.visualizers.plots
   :members:
