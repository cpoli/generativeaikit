llmkit.autoencoders
===================

.. include:: /_generated/nav/autoencoders.rst

.. automodule:: llmkit.autoencoders
   :no-members:

Models that learn a code by reconstructing their input, in five families. The
energy-based models (Boltzmann machines, RBMs, Helmholtz machines and deep belief nets)
are kept small enough that every partition function and likelihood is an exact sum, so
sampling-based training can be checked against the truth. The deterministic
autoencoders cover the linear case, which recovers PCA, Kramer's nonlinear PCA and the
denoising autoencoder with its link to the score. The variational models are the VAE
with its ELBO and importance-weighted bounds, a GRU sentence VAE for posterior
collapse, and the beta-VAE tools. The discrete models are the VQ-VAE, a two-level
VQ-VAE-2 and a transformer prior over their codes. The last family is the masked
autoencoder.

Every name below is also available directly from ``llmkit.autoencoders``. The
:class:`~llmkit.autoencoders.systems.vq.VectorQuantizer`,
:class:`~llmkit.autoencoders.systems.vq.VQVAE` and
:func:`~llmkit.autoencoders.systems.vq.straight_through` interfaces are kept stable for
:mod:`llmkit.multimodal`, which tokenizes images with them. Plotting helpers live in
:mod:`llmkit.autoencoders.visualizers.plots`, which ``import llmkit`` does not load.

Results
-------

.. automodule:: llmkit.autoencoders.core.base
   :members:

Boltzmann machines
------------------

.. automodule:: llmkit.autoencoders.systems.boltzmann
   :members:

Restricted Boltzmann machines
-----------------------------

.. automodule:: llmkit.autoencoders.systems.rbm
   :members:

Helmholtz machines
------------------

.. automodule:: llmkit.autoencoders.systems.helmholtz
   :members:

Deep belief nets
----------------

.. automodule:: llmkit.autoencoders.systems.dbn
   :members:

Deterministic autoencoders
--------------------------

.. automodule:: llmkit.autoencoders.systems.autoencoder
   :members:

Variational autoencoders
------------------------

.. automodule:: llmkit.autoencoders.systems.vae
   :members:

Sentence VAE
------------

.. automodule:: llmkit.autoencoders.systems.text_vae
   :members:

Disentanglement
---------------

.. automodule:: llmkit.autoencoders.systems.beta_vae
   :members:

Vector quantization
-------------------

.. automodule:: llmkit.autoencoders.systems.vq
   :members:

Code priors
-----------

.. automodule:: llmkit.autoencoders.systems.prior
   :members:

Masked autoencoders
-------------------

.. automodule:: llmkit.autoencoders.systems.mae
   :members:

Data
----

.. automodule:: llmkit.autoencoders.utils.data
   :members:

Linear algebra and losses
-------------------------

.. automodule:: llmkit.autoencoders.utils.linalg
   :members:

.. automodule:: llmkit.autoencoders.utils.losses
   :members:

Plots
-----

.. automodule:: llmkit.autoencoders.visualizers.plots
   :members:
