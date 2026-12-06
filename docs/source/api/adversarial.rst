llmkit.adversarial
==================

.. include:: /_generated/nav/adversarial.rst

.. automodule:: llmkit.adversarial
   :no-members:

Every public name in ``core.base``, ``systems`` and ``utils`` is re-exported as
``llmkit.adversarial.<name>``; for example ``llmkit.adversarial.train_gan`` is
:func:`llmkit.adversarial.systems.gan.train_gan`, the training loop that every
2D and image GAN in the gallery shares. Runs return frozen results such as
:class:`~llmkit.adversarial.core.base.GANResult`, and mode coverage on the 2D
mixtures is a :class:`~llmkit.adversarial.core.base.ModeCoverage`. Plots live in
:mod:`llmkit.adversarial.visualizers.plots`, which ``import llmkit`` does not
load. The history behind each module is in
:doc:`/history/adversarial_breakthroughs`.

Core types
----------

.. automodule:: llmkit.adversarial.core.base
   :members:

Predictability minimization
---------------------------

.. automodule:: llmkit.adversarial.systems.predictability
   :members:

The GAN game, conditioning and training
---------------------------------------

.. automodule:: llmkit.adversarial.systems.gan
   :members:

Adversarial losses
------------------

.. automodule:: llmkit.adversarial.systems.losses
   :members:

f-divergences and the Wasserstein distance
------------------------------------------

.. automodule:: llmkit.adversarial.systems.divergences
   :members:

Generators, critics, penalties and spectral normalization
---------------------------------------------------------

.. automodule:: llmkit.adversarial.systems.networks
   :members:

Feature matching and minibatch discrimination
---------------------------------------------

.. automodule:: llmkit.adversarial.systems.feature_matching
   :members:

Unrolled GANs
-------------

.. automodule:: llmkit.adversarial.systems.unrolled
   :members:

Two-player games: Dirac-GAN and TTUR
------------------------------------

.. automodule:: llmkit.adversarial.systems.games
   :members:

pix2pix and CycleGAN
--------------------

.. automodule:: llmkit.adversarial.systems.translation
   :members:

Progressive growing
-------------------

.. automodule:: llmkit.adversarial.systems.progressive
   :members:

Style-based generators
----------------------

.. automodule:: llmkit.adversarial.systems.stylegan
   :members:

Truncation
----------

.. automodule:: llmkit.adversarial.systems.truncation
   :members:

VQGAN
-----

.. automodule:: llmkit.adversarial.systems.vqgan
   :members:

Utilities: mixtures, mode coverage and synthetic codes
------------------------------------------------------

.. automodule:: llmkit.adversarial.utils
   :members:

Visualizers
-----------

.. automodule:: llmkit.adversarial.visualizers.plots
   :members:
