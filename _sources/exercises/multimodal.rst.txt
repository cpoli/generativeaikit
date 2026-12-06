Exercises: generativeaikit.multimodal
=====================================

.. include:: /_generated/nav/multimodal.rst

Each problem comes from the exercise at the end of a gallery example. Try it in the
example's notebook first, then open the solution. Every solution is run by the
documentation build, so its code is known to work. The problems follow the order of
:doc:`the history page </history/multimodal_breakthroughs>`; each takes a few seconds.

.. testsetup:: *

   from generativeaikit import datasets as ds
   from generativeaikit import neural as nn

   mm = generativeaikit.multimodal

1. DeViSE: one-hot word vectors
-------------------------------

From :doc:`/api/gallery/multimodal/alignment/plot_02_devise`. Replace the random word
vectors by one-hot vectors (``np.eye(10)``). Does zero-shot accuracy on the held-out
(colour, shape) combinations change?

.. dropdown:: Solution

   .. doctest::

      >>> data, test = mm.image_text(1500, seed=0), mm.image_text(500, seed=1)
      >>> new = np.array([ds.COLOURS.index(c) * 4 + ds.SHAPES.index(s) for c, s in mm.HELD_OUT])
      >>> idx, held = np.flatnonzero(data.train), ~test.train
      >>> random = np.random.default_rng(0).normal(size=(10, 16))
      >>> for name, words in (("random", random), ("one-hot", np.eye(10))):
      ...     labels = mm.label_vectors(words / np.linalg.norm(words, axis=1, keepdims=True))
      ...     model = mm.DeViSE(192, 64, labels.shape[1], seed=0)
      ...     loss = lambda m, b: mm.devise_loss(
      ...         m(data.pixels[b]), labels, data.combination[b], margin=0.2)
      ...     opt = nn.Adam(model.parameters(), lr=3e-3)
      ...     _ = nn.train(model, lambda g: g.choice(idx, 64), loss, opt, 600, seed=0)
      ...     S = model.scores(test.pixels, labels)[held][:, new]
      ...     print(name, round(float(np.mean(new[S.argmax(1)] == test.combination[held])), 2))
      random 1.0
      one-hot 0.98

   Hardly at all. What carries zero-shot transfer is that a label's vector is the
   *sum* of its colour and shape vectors, so "red circle" shares a direction with "red
   square" and with "blue circle". One-hot word vectors are orthogonal, which is the
   cleanest possible version of that structure. Real word2vec vectors add something
   this grammar cannot show: similar words (crimson, scarlet) lie close together.

2. CLIP: a batch of four
------------------------

From :doc:`/api/gallery/multimodal/alignment/plot_10_clip`. Train with ``batch=4``.
Why does a contrastive loss want large batches?

.. dropdown:: Solution

   .. doctest::

      >>> data, test = mm.image_text(1500, seed=0), mm.image_text(600, seed=1)
      >>> for batch in (4, 32):
      ...     model = mm.DualEncoder(192, 16, hidden=64, scale=10.0, seed=0)
      ...     _ = mm.train_dual_encoder(model, data, "clip", steps=600, batch=batch, seed=0)
      ...     print(batch, round(mm.retrieval_accuracy(model, test, ~test.train), 2))
      4 0.62
      32 0.84

   Each image is pushed away only from the other captions in its batch. With three
   negatives the task is easy (most of them differ in several attributes) and the
   encoders never learn the fine distinctions that retrieval among all 24 captions
   needs. CLIP used batches of 32,768 for the same reason; SigLIP's sigmoid loss
   makes small batches cheaper but does not remove the need for negatives.

3. WaveNet: no dilation
-----------------------

From :doc:`/api/gallery/multimodal/audio/plot_05_wavenet`. Use
``dilations=(1, 1, 1, 1, 1)``. How large is the receptive field, and can the model still
hold the 250 Hz period of 32 samples?

.. dropdown:: Solution

   .. doctest::

      >>> mm.receptive_field((1, 1, 1, 1, 1)), mm.receptive_field((1, 2, 4, 8, 16))
      (6, 32)

   Five undilated layers of kernel 2 see 6 samples, less than a fifth of one period
   of the 250 Hz tone (8000 / 250 = 32 samples). The model can still continue a local
   slope, but it cannot tell 250 Hz from 500 Hz by looking back one period. Doubling
   dilations reach 32 samples with the same five layers: the receptive field grows
   exponentially in depth instead of linearly.

4. SoundStream: one big codebook
--------------------------------

From :doc:`/api/gallery/multimodal/audio/plot_12_soundstream`. Spend the same bits per
frame as one codebook instead of residual stages. Why is that impractical at 16 bits,
and what does RVQ buy? Compare at 8 bits.

.. dropdown:: Solution

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> train = ds.tones(rng.uniform(200, 1200, 24), sr=8000, seconds=0.25, noise=0.01, seed=0)
      >>> test = ds.tones(np.array([330.0, 660.0, 990.0]), sr=8000, seconds=0.25, noise=0.01, seed=1)
      >>> x, y = mm.frames(train.waves, 16), mm.frames(test.waves, 16)
      >>> for stages, k in ((1, 256), (2, 16)):
      ...     rvq = mm.fit_rvq(x, stages=stages, k=k, seed=0)
      ...     snr = mm.snr_db(y, mm.rvq_decode(rvq, mm.rvq_encode(rvq, y)))
      ...     print(stages, k, rvq.bits_per_frame, stages * k, round(snr, 1))
      1 256 8.0 256 17.1
      2 16 8.0 32 10.9

   At equal bits a single codebook is more accurate (a residual code is a constrained
   product code), but it needs :math:`2^b` entries: 256 here, 65,536 at 16 bits, which
   is more than the 1,500 training frames and far too many to search per frame. Four
   stages of 16 entries spend the same 16 bits with 64 entries in all. RVQ also gives
   a bitrate dial for free: decoding with fewer stages is a coarser code from the same
   model.

5. BLIP-2: how many queries?
----------------------------

From :doc:`/api/gallery/multimodal/bridges/plot_14_blip2`. Vary the number of queries
from 1 to 4. Which attribute suffers most with one query?

.. dropdown:: Solution

   .. doctest::

      >>> data, test = mm.image_text(1500, seed=0), mm.image_text(300, seed=1)
      >>> vit = mm.ViT(patch=4, d_model=24, n_layers=1, n_heads=2, seed=0)
      >>> _ = mm.train_vit(vit, data, steps=300, batch=64, lr=3e-3, seed=0)
      >>> lm = mm.caption_lm(data, d_model=32, n_layers=1, steps=300)
      >>> scores = {}
      >>> for q in (1, 2, 4):
      ...     bridge = mm.BLIP2(vit, lm, n_queries=q, seed=0)
      ...     _ = mm.train_bridge(bridge, data, steps=800, batch=32, lr=1e-2, seed=0)
      ...     s = mm.attribute_scores(bridge.caption(test.images), test)
      ...     scores[q] = [s.shape, s.colour, s.size, s.position]
      >>> shape, colour, size, position = scores[1]
      >>> shape < colour < position < size  # one query: shape suffers most
      True
      >>> min(scores[4]) > 0.95  # four queries recover every attribute
      True

   With one query the scores are roughly shape 0.3, colour 0.45, position 0.65 and
   size 0.99; two queries fix position and most of shape (about 0.95 and 0.85) but
   not colour (about 0.5). Shape, then colour. Size is a single bit (how many pixels are lit) and survives
   any bottleneck; shape and colour are spread over the patches and need separate
   queries to be read out. The Q-Former is a bottleneck by design: BLIP-2 uses 32
   queries for 257 ViT tokens, enough for the content and far cheaper for the LLM.

6. Chameleon: only one order
----------------------------

From :doc:`/api/gallery/multimodal/generation/plot_17_chameleon`. Train on
``orders=("text-image",)`` only and caption the test images. Why does it fail?

.. dropdown:: Solution

   .. doctest::

      >>> data, test = mm.image_text(1000, seed=0), mm.image_text(300, seed=1)
      >>> tok = mm.fit_image_tokenizer(data, codebook_size=32, n_codes=4, hidden=64,
      ...                              steps=2000, seed=0)
      >>> for orders in (("text-image",), mm.ORDERS):
      ...     model = mm.MixedModal(tok, d_model=32, n_layers=2, n_heads=2, seed=0)
      ...     _ = mm.train_mixed_modal(model, data, orders=orders, steps=800, seed=0)
      ...     s = mm.attribute_scores(model.caption(test.images), test)
      ...     print(len(orders), round(s.colour, 2), round(s.size, 2))
      1 0.07 0.26
      2 0.87 0.89

   Trained only on caption-then-image sequences, the model has never seen text
   *after* image tokens, so its caption is a draw from the text prior that ignores the
   image (colour 0.07, below the chance of 1/6). A causal model learns
   :math:`p(\text{later} \mid \text{earlier})` and nothing else; early fusion pays off
   only when the training data contains both directions, which is why Chameleon trains
   on interleaved documents.
