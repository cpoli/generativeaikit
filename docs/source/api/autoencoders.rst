generativeaikit.autoencoders
============================

.. include:: /_generated/nav/autoencoders.rst

.. automodule:: generativeaikit.autoencoders
   :no-members:

Models that learn a code by reconstructing their input, in five families. The
energy-based models (Boltzmann machines, RBMs, Helmholtz machines and deep belief nets)
are kept small enough that every partition function and likelihood is an exact sum, so
sampling-based training can be checked against the truth. The deterministic
autoencoders cover the linear case, which recovers PCA, Kramer's nonlinear PCA, the
denoising autoencoder with its link to the score, sparse coding, the deep autoencoder
pretrained by RBMs, and the adversarial and Wasserstein autoencoders. The variational
models are probabilistic PCA, the VAE with its ELBO and importance-weighted bounds, a GRU
sentence VAE for posterior collapse, the beta-VAE tools, the conditional and
semi-supervised VAE and the ladder VAE. The discrete models are the VQ-VAE, a two-level
VQ-VAE-2, a transformer prior over their codes and the Gumbel-softmax relaxation. The
last family is the masked autoencoder.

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

Sparse coding
-------------

.. automodule:: generativeaikit.autoencoders.systems.sparse_coding
   :members:

Probabilistic PCA
-----------------

.. automodule:: generativeaikit.autoencoders.systems.ppca
   :members:

Deep autoencoders
-----------------

.. automodule:: generativeaikit.autoencoders.systems.deep_autoencoder
   :members:

Conditional and semi-supervised VAEs
------------------------------------

.. automodule:: generativeaikit.autoencoders.systems.conditional_vae
   :members:

Adversarial and Wasserstein autoencoders
----------------------------------------

.. automodule:: generativeaikit.autoencoders.systems.wae
   :members:

Ladder VAEs
-----------

.. automodule:: generativeaikit.autoencoders.systems.ladder
   :members:

Gumbel-softmax
--------------

.. automodule:: generativeaikit.autoencoders.systems.gumbel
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
