Exercises: generativeaikit.autoencoders
=======================================

.. include:: /_generated/nav/autoencoders.rst

These exercises extend the gallery examples of :mod:`generativeaikit.autoencoders`. Each one runs
in about a second; try it before opening the solution.

1. When contrastive divergence is nearly exact
----------------------------------------------

In :doc:`/api/gallery/autoencoders/energy/plot_06_contrastive_divergence`, a strongly
coupled RBM (weights at scale 1.5) gives CD-1 a large gradient bias. Repeat the
measurement with weights drawn at scale 0.3. Why is CD-1 then nearly unbiased?

.. dropdown:: Solution

   .. doctest::

      >>> from generativeaikit import autoencoders as ae
      >>> pairs = np.repeat(np.array([[1.0, 1, 0, 0], [0, 0, 1, 1]]), 4000, axis=0)
      >>> def cd1_bias(scale):
      ...     rng = np.random.default_rng(2)
      ...     rbm = ae.RBM(rng.normal(0, scale, (4, 3)), rng.normal(0, 0.3, 4),
      ...                  rng.normal(0, 0.3, 3))
      ...     exact = ae.rbm_exact_gradient(rbm, pairs).weights
      ...     cd = ae.rbm_cd_gradient(rbm, pairs, k=1, seed=0)[0].weights
      ...     return float(np.abs(cd - exact).max())
      >>> strong, weak = cd1_bias(1.5), cd1_bias(0.3)
      >>> bool(weak < 0.01 < strong), bool(strong > 10 * weak)
      (True, True)

   CD-k is biased by how far the chain is from equilibrium after :math:`k` steps. A
   Gibbs chain mixes at a rate set by the couplings: with weak weights each layer is
   nearly independent of the other, one step already forgets the starting data, and
   :math:`p_1 \approx p_\infty`. That is also why CD-1 works well early in training,
   when the weights are small, and degrades as the model sharpens (Carreira-Perpiñán
   and Hinton, 2005).

2. The learned basis is not the principal one
---------------------------------------------

In :doc:`/api/gallery/autoencoders/deterministic/plot_03_linear_autoencoder_pca`, the
6-2 linear autoencoder spans the top two principal directions. Show that its decoder
columns are generally *not* orthogonal, and recover the principal directions from them.

.. dropdown:: Solution

   .. doctest::

      >>> from generativeaikit import autoencoders as ae
      >>> from generativeaikit.autoencoders.utils.linalg import principal_angles
      >>> rng = np.random.default_rng(0)
      >>> rotation = np.linalg.qr(rng.standard_normal((6, 6)))[0]
      >>> x = rng.standard_normal((400, 6)) * np.array([3, 2, 1, 0.5, 0.3, 0.1]) @ rotation
      >>> model = ae.Autoencoder((6, 2), rng=0)
      >>> _ = ae.train_autoencoder(model, x + 1.0, 2000, lr=0.02, batch_size=64)
      >>> D = model.decoder.layers[0].weight.data.T
      >>> cosine = D[:, 0] @ D[:, 1] / np.linalg.norm(D, axis=0).prod()
      >>> bool(abs(cosine) > 0.1)
      True
      >>> basis = np.linalg.qr(D)[0]                    # an orthonormal basis of the span
      >>> code = (x - x.mean(axis=0)) @ basis
      >>> _, vecs = np.linalg.eigh(np.cov(code.T))      # PCA inside the 2-d code space
      >>> top = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)[2][:2].T
      >>> bool(principal_angles(basis @ vecs[:, ::-1][:, :1], top[:, :1])[0] < 0.05)
      True

   The squared error depends on :math:`DE` only, and :math:`DE = (DA)(A^{-1}E)` for any
   invertible :math:`A`, so every basis of the principal subspace is a minimum. Nothing
   in the loss prefers an orthogonal one. Orthonormalizing the columns and diagonalizing
   the covariance of the code recovers the components themselves, up to sign.

3. The beta of a Gaussian VAE is a noise variance
-------------------------------------------------

In :doc:`/api/gallery/autoencoders/variational/plot_12_beta_vae`, the decoder has a
fixed noise variance of 0.05. Show that training with noise variance 0.1 and
:math:`\beta = 1` has the same optimum as noise variance 0.05 and :math:`\beta = 2`.

.. dropdown:: Solution

   .. doctest::

      >>> from generativeaikit import autoencoders as ae
      >>> from generativeaikit import neural as nn
      >>> from generativeaikit.autoencoders.utils.losses import gaussian_kl
      >>> from generativeaikit.datasets import digits
      >>> X = digits(64, seed=0).images.reshape(64, -1)
      >>> vae = ae.VAE(64, 4, hidden=(32,), likelihood="gaussian", noise_var=0.1, rng=0)
      >>> with nn.no_grad():
      ...     kl = gaussian_kl(*vae.encode(nn.Tensor(X))).data
      >>> one = ae.elbo(vae, X, seed=0)              # noise 0.1, beta 1
      >>> vae.noise_var = 0.05
      >>> two = ae.elbo(vae, X, seed=0) - kl         # noise 0.05, beta 2: one more KL
      >>> d = 64
      >>> c = -d * np.log(2 * np.pi * 0.1) + 0.5 * d * np.log(2 * np.pi * 0.05)
      >>> bool(np.allclose(two, 2 * one - c))
      True

   With squared error :math:`S` and KL :math:`K`, the first objective is
   :math:`-S/(2 \cdot 0.1) - K` and the second is :math:`-S/(2 \cdot 0.05) - 2K`, which is
   exactly twice the first, plus a constant that depends on neither the encoder nor the
   decoder. Scaling a loss by 2 does not move its optimum. So :math:`\beta` in a
   Gaussian VAE only sets the assumed pixel noise, and "beta > 1" is the same model
   with a blurrier likelihood.

4. A circle has no one-number code
----------------------------------

In :doc:`/api/gallery/autoencoders/deterministic/plot_04_kramer_nonlinear_pca`, a
2-16-1 network encodes a half circle almost perfectly. Train it on the *full* circle.
Why can no continuous one-unit code succeed there?

.. dropdown:: Solution

   .. doctest::

      >>> from generativeaikit import autoencoders as ae
      >>> def final_error(span):
      ...     theta = np.random.default_rng(0).uniform(0, span, 500)
      ...     points = np.c_[np.cos(theta), np.sin(theta)]
      ...     model = ae.Autoencoder((2, 16, 1), rng=0)
      ...     return ae.train_autoencoder(model, points, 2000, lr=0.02, batch_size=64).final_loss
      >>> arc, circle = final_error(np.pi), final_error(2 * np.pi)
      >>> bool(circle > 50 * arc)
      True

   A continuous encoder :math:`G` from the circle to the real line cannot be injective:
   by the intermediate value theorem, going round the circle, :math:`G` must take some
   value twice (the Borsuk--Ulam theorem in one dimension gives two antipodal points
   with the same code). The decoder then maps both points to one place, so some
   arc of the circle is always reconstructed badly. A half circle is homeomorphic to an
   interval, so an angle-like code exists. The circle needs two code units, or a code on
   a circle, such as :math:`(\cos\theta, \sin\theta)`.

5. Large patches leave the encoder nothing to see
-------------------------------------------------

In :doc:`/api/gallery/autoencoders/masked/plot_15_masked_autoencoder`, the 8x8 digits
are cut into 16 patches of 2x2. Use 4x4 patches at mask ratio 0.75. How many patches
does the encoder see, and why does the error rise?

.. dropdown:: Solution

   .. doctest::

      >>> from generativeaikit import autoencoders as ae
      >>> model = ae.MAE(8, 4, d_model=16, n_layers=1, decoder_dim=16, rng=0)
      >>> _, mask = model.predict(np.zeros((3, 8, 8)), 0.75, np.random.default_rng(0))
      >>> model.count, (~mask).sum(axis=1).tolist()
      (4, [1, 1, 1])

   There are only four patches, so the encoder sees one quarter of the digit and the
   decoder must guess the other three from it. A seven-segment digit is hard to
   identify from one corner, so the best prediction falls back towards the average of
   the digits consistent with that corner. With 2x2 patches the same ratio still shows
   four scattered pieces, which together pin the digit down. In the paper, a 16x16 patch
   is one of 196 in a 224x224 image, and 49 remain visible.

6. Dead codes in a large codebook
---------------------------------

In :doc:`/api/gallery/autoencoders/discrete/plot_13_vq_vae`, all 16 codes are used.
Train the same VQ-VAE with a codebook of 64. How many codes are never chosen, and how
could they be revived?

.. dropdown:: Solution

   .. doctest::

      >>> from generativeaikit import autoencoders as ae
      >>> from generativeaikit.datasets import digits
      >>> X = digits(512, seed=0).images.reshape(512, -1)
      >>> runs = {K: ae.train_vqvae(ae.VQVAE(64, 4, K, rng=0), X, 1500, batch_size=64)
      ...         for K in (16, 64)}
      >>> [int((runs[K].usage == 0).sum()) for K in (16, 64)]
      [0, 7]
      >>> bool(runs[64].perplexity[-1] < 0.8 * 64)
      True

   A code receives gradient only when it is the nearest neighbour of some encoder
   output. One that starts far from all of them never wins, never moves, and stays
   dead; the more codes there are, the more of them start in empty regions. The usual
   cures move dead codes back to the data: re-initialize each unused code to a random
   recent encoder output every few hundred steps, initialize the codebook from encoder
   outputs (k-means), or update the codes with an exponential moving average of their
   assigned vectors as in the VQ-VAE paper's appendix.
