Exercises: generativeaikit.multimodal
=====================================

.. include:: /_generated/nav/multimodal.rst

Each problem comes from the exercise at the end of a gallery example. Try it in the
example's notebook first, then open the solution. Every solution is run by the
documentation build, so its code is known to work. Problems 1 to 6 and 7 to 13 each follow
the order of :doc:`the history page </history/multimodal_breakthroughs>`; each takes a few
seconds.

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

7. Canonical correlation: a ridge against overfitting
-----------------------------------------------------

From :doc:`/api/gallery/multimodal/alignment/plot_18_cca`. With 100 pairs, how does ``reg``
change the training and held-out correlations?

.. dropdown:: Solution

   .. doctest::

      >>> data, test = mm.image_text(100, seed=0), mm.image_text(500, seed=1)
      >>> x, y = data.pixels, mm.caption_counts(data)
      >>> tx, ty = test.pixels, mm.caption_counts(test)
      >>> train, held_out = {}, {}
      >>> for reg in (0.0, 0.01, 1.0):
      ...     r = mm.cca(x, y, 3, reg=reg)
      ...     a, b = r.project_x(tx), r.project_y(ty)
      ...     train[reg] = r.correlations.mean()
      ...     held_out[reg] = np.mean([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(3)])
      >>> bool(train[0.0] > 0.99 and held_out[0.0] < 0.7)  # perfect in training only
      True
      >>> bool(train[0.01] > 0.9 and held_out[0.01] > 0.8)
      True
      >>> bool(train[1.0] < 0.5 and held_out[1.0] > 0.75)
      True

   There are 192 pixels and 100 pairs, so without a ridge some combination of pixels fits
   any target exactly: the training correlations are 1 and mean nothing. ``reg`` adds a
   constant to every variance, which makes directions of tiny variance expensive. At 0.01
   the held-out correlations are close to 0.9. At 1.0 they are nearly as good, but the
   *reported* correlations drop to about 0.4, because the ridge inflates the variances they
   are divided by. Choose ``reg`` on held-out pairs, not on the reported value.

8. CTC: what the blank is for
-----------------------------

From :doc:`/api/gallery/multimodal/audio/plot_19_ctc`. The network trained on the true
timing makes more errors than CTC. Which ones, and why?

.. dropdown:: Solution

   .. doctest::

      >>> data, test = mm.tone_speech(600, seed=0), mm.tone_speech(200, seed=1)
      >>> y = test.labels
      >>> twice = ((y[:, 1:] == y[:, :-1]) & (y[:, 1:] > 0)).any(axis=1)
      >>> def error(paths, rows):
      ...     return mm.label_error_rate([p for p, r in zip(paths, rows) if r], y[rows])
      >>> model = mm.CTCNet(seed=0)
      >>> _ = mm.train_ctc(model, data, data.alignment, steps=300, seed=0)
      >>> read = mm.transcribe(model, test.features)
      >>> error(read, twice) > 0.15, error(read, ~twice) < 0.03
      (True, True)
      >>> perfect = [mm.collapse(path) for path in test.alignment]  # every frame right
      >>> round(error(perfect, twice), 2), error(perfect, ~twice)
      (0.22, 0.0)

   Nearly all of them are repeated symbols. When a symbol is said twice without a pause, the
   true timing reads "2 2 2 2 2 2" and collapses to a single 2, so even a network that gets
   every frame right loses 22% of the symbols in those utterances. CTC is trained on the
   transcript, and its only way to write "2 2" is to put a blank between them, so it learns to
   detect the start of each tone rather than to label its whole length.

9. Visual question answering: habits and evidence
-------------------------------------------------

From :doc:`/api/gallery/multimodal/conditioning/plot_20_vqa`. Remove the pixel noise. Does the
model that sees the image still lean on habits?

.. dropdown:: Solution

   .. doctest::

      >>> data, test = mm.image_text(6000, seed=0), mm.image_text(3000, seed=1)
      >>> habits = mm.ask_open_questions(data, 8000, bias=0.8, seed=1)
      >>> same = mm.ask_open_questions(test, 2000, bias=0.8, seed=5)
      >>> new = mm.ask_open_questions(test, 2000, bias=0.8, shift=1, seed=5)
      >>> drop = {}
      >>> for noise in (0.0, 0.6):
      ...     rng = np.random.default_rng(0)
      ...     x = data.pixels + noise * rng.normal(size=data.pixels.shape)
      ...     tx = test.pixels + noise * rng.normal(size=test.pixels.shape)
      ...     model = mm.VQANet(seed=0)
      ...     _ = mm.train_open_vqa(model, x, habits, steps=500, seed=0)
      ...     drop[noise] = (mm.open_vqa_accuracy(model, tx, same)
      ...                    - mm.open_vqa_accuracy(model, tx, new))
      >>> drop[0.0] < 0.05, drop[0.6] > 0.1
      (True, True)

   Hardly: on clean images it is right about 99% of the time whichever habits hold. A habit
   is a prior, and a model that weighs evidence properly uses its prior only where the
   evidence is weak. With noise the prior is worth having, as long as the test set shares it.
   So a language shortcut shows up most where the vision part is poor, and a test with the same
   habits as the training set hides it.

10. wav2vec 2.0: a fairer baseline
----------------------------------

From :doc:`/api/gallery/multimodal/audio/plot_21_wav2vec`. The untrained network sees the same
frames. Is a wider window of raw spectrum a fairer baseline?

.. dropdown:: Solution

   .. doctest::

      >>> from dataclasses import replace
      >>> labelled = mm.tone_speech(300, noise=0.6, seed=20)
      >>> test = mm.tone_speech(300, noise=0.6, seed=1)
      >>> def widen(data, w):
      ...     f, t = np.pad(data.features, ((0, 0), (w, w), (0, 0))), data.features.shape[1]
      ...     stacked = [f[:, k : k + t] for k in range(2 * w + 1)]
      ...     return replace(data, features=np.concatenate(stacked, axis=2))
      >>> error = [mm.readout_error(None, widen(labelled, w), widen(test, w)) for w in (0, 1, 2)]
      >>> error[0] > error[1] > error[2]
      True
      >>> error[0] > 0.25, error[2] < 0.15
      (True, True)

   Yes. With all 300 labelled utterances, a window of five frames cuts the error of the raw
   spectrum from 0.29 to 0.12, which is *below* the 0.18 of the pre-trained network; with 10
   utterances it reaches 0.21 against 0.23. Averaging neighbouring frames removes noise, and
   that is most of what pre-training discovered here. The sounds are steady tones, for which
   the spectrum is already the right representation. Real speech is not like that, which is
   where the paper's gains come from. A baseline should be given the same context as the model.

11. Perceiver: how many latents?
--------------------------------

From :doc:`/api/gallery/multimodal/conditioning/plot_22_perceiver`. How many latents does the
task need? Try 1, 2 and 16.

.. dropdown:: Solution

   .. doctest::

      >>> def pairs(n, seed):
      ...     d = mm.image_text(n, seed=seed)
      ...     tone = np.random.default_rng(seed + 100).integers(0, 4, n)
      ...     waves = ds.tones(500.0 + 400.0 * tone, seconds=0.1, noise=0.3, seed=seed + 200).waves
      ...     elements = [mm.image_elements(d.images), mm.audio_elements(waves)]
      ...     return np.concatenate(elements, axis=1), 4 * d.shape + tone
      >>> (x, y), (tx, ty) = pairs(3000, 0), pairs(600, 1)
      >>> accuracy = []
      >>> for n_latents in (1, 2, 16):
      ...     model = mm.Perceiver(16, n_latents=n_latents, seed=0)
      ...     _ = mm.train_perceiver(model, x, y, steps=600, seed=0)
      ...     accuracy.append(mm.perceiver_accuracy(model, tx, ty))
      >>> min(accuracy) > 0.8  # chance is 1/16
      True

   One is almost enough: averaged over five seeds, the accuracy is about 0.93 with one latent,
   0.94 with two and 0.96 with sixteen, and seeds differ by more than that. The answer is
   one of 16 classes, which fits easily in one vector of 32 numbers, and the latent reads the
   input twice. The number of latents bounds how much of the
   input can be kept, not how large the input may be. The paper uses 512 for ImageNet.

12. Modality gap: two encoders, one modality
--------------------------------------------

From :doc:`/api/gallery/multimodal/alignment/plot_23_modality_gap`. Is the gap a property of the
two modalities? Embed the same images with two untrained encoders.

.. dropdown:: Solution

   .. doctest::

      >>> pixels = mm.image_text(400, seed=1).pixels
      >>> def embed(seed):
      ...     encoder = mm.DualEncoder(192, 32, seed=seed)
      ...     return mm.normalize(encoder.embed_images(pixels)).data
      >>> clouds = [embed(seed) for seed in range(4)]
      >>> min(mm.modality_gap(clouds[0], c) for c in clouds[1:]) > 0.6
      True
      >>> u, v = np.random.default_rng(0).normal(size=(2, 400, 32))
      >>> mm.modality_gap(u, v) < 0.1  # without a cone there is no gap
      True

   No. Two encoders of the *same* images, differing only in their random weights, are 0.69 to
   0.83 apart, as far as images are from captions (0.79). Each untrained network sends all of its
   inputs in roughly one direction, and two random directions in 32 dimensions are nearly
   perpendicular. The gap comes from having two networks, not from having two modalities.

13. Object hallucination: the model that always says yes
--------------------------------------------------------

From :doc:`/api/gallery/multimodal/bridges/plot_24_pope`. A model that answers "yes" to
everything: what are its recall, accuracy and F1?

.. dropdown:: Solution

   .. doctest::

      >>> scenes = mm.object_scenes(500, seed=0)
      >>> _, _, answer = mm.pope_questions(scenes)
      >>> s = mm.poll_scores(np.ones(len(answer), dtype=int), answer)
      >>> s.recall, s.accuracy, round(s.f1, 3), s.hallucination_rate
      (1.0, 0.5, 0.667, 1.0)

   The poll is balanced, so accuracy is :math:`1/2` and precision is :math:`1/2`, and
   :math:`F_1 = 2 \cdot \tfrac12 \cdot 1 / (\tfrac12 + 1) = 2/3`. An F1 of 0.67 looks like
   partial skill and is none at all, which is why POPE also reports the share of "yes"
   answers. The hallucination rate, the share of absent objects said to be there, shows the
   problem directly.
