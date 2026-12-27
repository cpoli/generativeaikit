From noise to images
====================

Text-to-image systems combine three ideas: a compressed space for pictures, a model
that turns noise into data, and a link between pictures and words. This page builds
a toy version of each, on 8 by 8 pictures and points in the plane, so each trains
in seconds.

1. Compress: a variational autoencoder
--------------------------------------

The pictures are soft blobs whose position and size vary. An autoencoder squeezes
the 64 pixels through three numbers, the *latent* code, and rebuilds them. A
*variational* autoencoder also keeps the codes close to a standard Gaussian, so that
a random code decodes to a plausible picture.

.. doctest::

   >>> from generativeaikit import autoencoders as ae
   >>> pictures = ae.sprites(512, seed=0).images.reshape(512, -1)
   >>> pictures.shape
   (512, 64)
   >>> vae = ae.VAE(64, 3, hidden=(64,), rng=0)
   >>> run = ae.train_vae(vae, pictures, steps=600, seed=0)
   >>> bool(run.losses[-10:].mean() < 0.6 * run.losses[:10].mean())
   True
   >>> vae.sample(4, seed=0).shape
   (4, 64)

Latent diffusion runs the next step in such a compressed space, where each
denoising step is cheaper.

2. Generate: diffusion
----------------------

A diffusion model destroys data by adding noise over many steps, and trains a
network to predict that noise. To see where its samples land, use data we can
check by eye: eight clusters on a ring, each with a label.

.. doctest::

   >>> from generativeaikit import diffusion as df
   >>> from generativeaikit import neural as nn
   >>> angle = np.arange(8) * np.pi / 4
   >>> ring = df.GaussianMixture(2 * np.c_[np.cos(angle), np.sin(angle)], np.ones(8) / 8, 0.1)
   >>> schedule = df.linear_schedule(200, 1e-3, 0.05)
   >>> net = df.ScoreMLP(2, 64, n_classes=8, rng=0)
   >>> noise = np.random.default_rng(0)
   >>> def points(rng):
   ...     label = rng.integers(8, size=256)
   ...     return ring.means[label] + 0.1 * rng.normal(size=(256, 2)), label
   >>> run = nn.train(net, points,
   ...                lambda m, b: df.ddpm_loss(m, b[0], schedule, noise, b[1], 0.2, 8),
   ...                nn.Adam(net.parameters(), lr=3e-3), steps=2000, seed=0)
   >>> bool(run.losses[-50:].mean() < 0.5 * run.losses[:20].mean())
   True

The ``0.2`` hides the label from one example in five, so the same network learns
both the whole ring (label 8, "no label") and each cluster. Generation starts from
pure noise. The trained steps can be skipped: 20 of the 200 are enough here.

.. doctest::

   >>> few = df.respace(schedule, 20)
   >>> start = np.random.default_rng(1).normal(size=(800, 2))
   >>> anywhere = df.ddim_sample(df.model_eps(net, 200, 8), start, few).x
   >>> share = df.mode_coverage(anywhere, ring)
   >>> bool(share.min() > 0)
   True
   >>> bool(share.sum() < 0.7)
   True

Every cluster is reached, but the second check is a warning: without a label this
small network leaves many points in the gaps between clusters. (``mode_coverage``
counts points within three standard deviations of a cluster.)

3. Steer: guidance
------------------

Give the network a label and the ambiguity goes away. *Classifier-free guidance*
goes further: it moves from the unlabelled prediction past the labelled one, by a
weight :math:`w`,

.. math::

   \hat\epsilon = \epsilon_\text{none} + w\,(\epsilon_\text{label} - \epsilon_\text{none}).

.. doctest::

   >>> labelled, unlabelled = df.model_eps(net, 200, 2), df.model_eps(net, 200, 8)
   >>> for w in (1.0, 2.0):
   ...     x = df.ddim_sample(df.cfg_eps(labelled, unlabelled, w), start, few).x
   ...     print(w, bool(df.mode_coverage(x, ring)[2] > 0.9))
   1.0 True
   2.0 True

4. Connect to words: contrastive training
-----------------------------------------

A label from a list of eight is not a sentence. CLIP trains a picture encoder and a
text encoder together, so that a picture and its caption land close and mismatched
pairs land apart. The bundled task has coloured shapes with captions such as
"a large red bar in the top right".

.. doctest::

   >>> from generativeaikit import multimodal as mm
   >>> pairs = mm.image_text(512, seed=0)
   >>> clip = mm.DualEncoder(192, 16, hidden=64, scale=10.0, seed=0)
   >>> unseen = ~pairs.train
   >>> bool(mm.retrieval_accuracy(clip, pairs, unseen) < 0.15)
   True
   >>> _ = mm.train_dual_encoder(clip, pairs, "clip", steps=300, seed=0)
   >>> bool(mm.retrieval_accuracy(clip, pairs, unseen) > 0.5)
   True

There are 24 captions to choose from, so chance is about 0.04. The scored pictures
show combinations of colour and shape that never appeared in training.

What this shows
---------------

* A text-to-image system is assembled from parts that can be studied, and can fail,
  one at a time.
* Conditioning helps quality as well as control: the same network places its samples
  far better when told which cluster to aim for.
* Reaching every mode and landing inside the modes are different measurements; check
  both.

See :doc:`/history/autoencoders_breakthroughs`,
:doc:`/history/diffusion_breakthroughs` and
:doc:`/history/multimodal_breakthroughs`.
