generativeaikit.autoencoders
============================

.. include:: /_generated/nav/autoencoders.rst

.. automodule:: generativeaikit.autoencoders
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

Every name below is also available directly from ``generativeaikit.autoencoders``. The
:class:`~generativeaikit.autoencoders.systems.vq.VectorQuantizer`,
:class:`~generativeaikit.autoencoders.systems.vq.VQVAE` and
:func:`~generativeaikit.autoencoders.systems.vq.straight_through` interfaces are kept stable for
:mod:`generativeaikit.multimodal`, which tokenizes images with them. Plotting helpers live in
:mod:`generativeaikit.autoencoders.visualizers.plots`, which ``import generativeaikit`` does not load.

Results
-------

.. automodule:: generativeaikit.autoencoders.core.base
   :members:

Boltzmann machines
------------------

.. automodule:: generativeaikit.autoencoders.systems.boltzmann
   :members:

Restricted Boltzmann machines
-----------------------------

.. automodule:: generativeaikit.autoencoders.systems.rbm
   :members:

Helmholtz machines
------------------

.. automodule:: generativeaikit.autoencoders.systems.helmholtz
   :members:

Deep belief nets
----------------

.. automodule:: generativeaikit.autoencoders.systems.dbn
   :members:

Deterministic autoencoders
--------------------------

.. automodule:: generativeaikit.autoencoders.systems.autoencoder
   :members:

Variational autoencoders
------------------------

.. automodule:: generativeaikit.autoencoders.systems.vae
   :members:

Sentence VAE
------------

.. automodule:: generativeaikit.autoencoders.systems.text_vae
   :members:

Disentanglement
---------------

.. automodule:: generativeaikit.autoencoders.systems.beta_vae
   :members:

Vector quantization
-------------------

.. automodule:: generativeaikit.autoencoders.systems.vq
   :members:

Code priors
-----------

.. automodule:: generativeaikit.autoencoders.systems.prior
   :members:

Masked autoencoders
-------------------

.. automodule:: generativeaikit.autoencoders.systems.mae
   :members:

Data
----

.. automodule:: generativeaikit.autoencoders.utils.data
   :members:

Linear algebra and losses
-------------------------

.. automodule:: generativeaikit.autoencoders.utils.linalg
   :members:

.. automodule:: generativeaikit.autoencoders.utils.losses
   :members:

Plots
-----

.. automodule:: generativeaikit.autoencoders.visualizers.plots
   :members:
