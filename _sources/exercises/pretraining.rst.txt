Exercises: generativeaikit.pretraining
======================================

.. include:: /_generated/nav/pretraining.rst

One exercise per gallery example, in the order of
:doc:`/history/pretraining_breakthroughs`. Each solution has a short doctest that checks
the mechanism the exercise turns on, and prose on how to run the full experiment. Where
the prose quotes numbers, they were measured with the example's own seeds; elsewhere it
says what to look for, because at this size the answer can change with the seed.

The doctests share this setup:

.. doctest::

   >>> pt = generativeaikit.pretraining
   >>> from generativeaikit.pretraining.utils import shakespeare_ids, windows
   >>> tok, ids = shakespeare_ids("train")
   >>> _, val = shakespeare_ids("val")
   >>> specials = pt.special_tokens(tok.vocab_size)

1. More labels
--------------

From :doc:`/api/gallery/pretraining/transfer/plot_01_pretrain_then_finetune`.

Repeat with 512 labelled windows instead of 64. Does the gap between the two starts
grow or shrink, and why?

.. dropdown:: Solution

   .. doctest::

      >>> test = pt.corruption_task(val, tok.vocab_size, 512, 32, rate=0.25, seed=2)
      >>> random_init = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, 32, seed=0)
      >>> test_features = pt.pooled_features(random_init, test.ids)
      >>> for n in (64, 512):
      ...     train = pt.corruption_task(ids, tok.vocab_size, n, 32, rate=0.25, seed=1)
      ...     probe = pt.linear_probe(
      ...         pt.pooled_features(random_init, train.ids), train.labels,
      ...         test_features, test.labels, ridge=1.0,
      ...     )
      ...     print(n, round(probe.test_accuracy, 3))
      64 0.607
      512 0.59

   Random features do not improve with more labels. Rerunning the example with
   ``N_LABELS = 512`` gives:

   ============  =================  ===================
   labels        fine-tune, random  fine-tune, pretrained
   ============  =================  ===================
   64            0.744              0.824
   512           0.928              0.953
   ============  =================  ===================

   The gap shrinks from 0.080 to 0.025. Labels and pretraining are partly substitutes:
   pretraining helps most when labels are scarce, which is the setting of Dai and Le's
   paper. The linear probe on pretrained features rises too (0.732 to 0.818) but the
   probe on random features does not, so the probe gap grows.

2. Snapshot ensembles
---------------------

From :doc:`/api/gallery/pretraining/schedules/plot_02_sgdr`.

Average the predictions of the three SGDR snapshots (Huang et al.'s "snapshot
ensembles"). Is the ensemble's held-out loss below the last snapshot's?

.. dropdown:: Solution

   A snapshot is the model just before a restart, where the rate reaches its minimum:

   .. doctest::

      >>> [round(pt.sgdr(s, 1e-2, 100, mult=2), 4) for s in (0, 99, 100, 299, 300)]
      [0.01, 0.0, 0.01, 0.0, 0.01]

   Save ``model.state_dict()`` at steps 99, 299 and 699 (periods 100, 200 and 400),
   load each into a fresh model, and average the *probabilities*
   (``nn.softmax(logits)``), not the logits, before taking the log loss on held-out
   windows. Averaging probabilities can never be worse than the average of the
   members' losses (the log is concave), but it can be worse than the best member. The
   ensemble helps when the snapshots are both good and different; here the early
   snapshots are much worse than the last, so check whether weighting the last one more
   heavily beats both.

3. Fixed loss scales
--------------------

From :doc:`/api/gallery/pretraining/precision/plot_03_mixed_precision`.

Find the range of fixed scales :math:`S = 2^k` that train as well as the dynamic
scaler. Why is the range so wide with Adam and would it be with SGD?

.. dropdown:: Solution

   The two edges of float16:

   .. doctest::

      >>> pt.FLOAT16_MAX, pt.FLOAT16_TINY
      (65504.0, 5.960464477539063e-08)
      >>> float(pt.to_float16(np.array([1e-8]))[0])
      0.0
      >>> float(pt.to_float16(np.array([1e-8 * 2**10]))[0])
      1.0251998901367188e-05
      >>> max(k for k in range(40) if np.isfinite(pt.to_float16(np.array([1e-3 * 2.0**k]))[0]))
      25

   Too small an :math:`S` flushes the small gradients to zero; too large overflows the
   largest ones, which with ``LossScaler(dynamic=False)`` skips every step. Sweep
   ``k`` from 0 to 24 and compare the final loss with the dynamic run. Adam divides each
   gradient by its own running RMS, so it is invariant to a constant factor: once the
   gradients are representable, the scale does not matter, and the range is wide.
   With SGD the scale is divided out before the update too, so the *update* is the same;
   the difference is that an SGD gradient that underflowed is lost for good, while Adam
   rescales whatever survives. Both lose the entries that flush to zero, which
   ``MixedPrecisionResult.underflow`` reports.

4. Shortest warmup
------------------

From :doc:`/api/gallery/pretraining/schedules/plot_04_large_batch_warmup`.

Find the shortest warmup that keeps the scaled run from diverging. How does it
change when the batch is 128 and the rate 1.6?

.. dropdown:: Solution

   .. doctest::

      >>> pt.linear_scaling(0.1, 128, 16)
      0.8
      >>> [round(pt.goyal_warmup(s, 0.8, 50), 3) for s in (0, 25, 50)]
      [0.0, 0.4, 0.8]

   Bisect the warmup length: a run diverges when its loss becomes ``nan`` or exceeds
   the loss at initialization. The danger is the first steps, when the weights are
   random and the gradients large, so what matters is roughly how many steps it takes
   to reach a stable region at a moderate rate. At twice the peak rate, expect to need
   a longer warmup, and at some rate no warmup is enough: linear scaling holds only up
   to a maximum batch, as Goyal et al. found beyond 8k images.

5. Which ULMFiT fix matters
---------------------------

From :doc:`/api/gallery/pretraining/transfer/plot_05_ulmfit`.

Separate the two fixes: run discriminative rates with a constant schedule, and the
slanted triangular schedule with one rate for every layer. Which one protects the
language model more?

.. dropdown:: Solution

   The two ingredients:

   .. doctest::

      >>> [round(pt.slanted_triangular(s, 1e-2, 100), 5) for s in (0, 10, 55, 99)]
      [0.00031, 0.01, 0.00516, 0.00042]
      >>> clf = pt.Classifier(pt.TinyTransformer(tok.vocab_size, 32, 2, 4, 32, seed=0), seed=0)
      >>> [f"{o.lr:.2e}" for o in pt.discriminative_optimizer(clf, 1e-2).optimizers]
      ['1.00e-02', '3.85e-03', '1.48e-03', '5.69e-04']

   For the first run, keep ``discriminative_optimizer`` but skip the schedule; for the
   second, use one ``nn.AdamW`` over ``clf.parameters()`` and set its ``lr`` from
   ``slanted_triangular`` at each step. Discriminative rates act on *where* the change
   goes: the embeddings and lower block move 7 to 18 times less. The schedule acts on
   *how much* changes in total. Forgetting is measured on the language-model loss, which
   lives in the lower layers and the embeddings, so expect the discriminative rates to
   protect it more, and the schedule mostly to stabilize the classifier.

6. The auxiliary LM loss
------------------------

From :doc:`/api/gallery/pretraining/transfer/plot_06_generative_pretraining`.

GPT fine-tunes on :math:`L_2 + \lambda L_1`, with the language-model loss :math:`L_1`
as an auxiliary term. Here half of the windows are corrupted text. What happens to the
held-out LM loss with ``lm_weight=0.5``, and why is this task a poor fit for the
auxiliary loss?

.. dropdown:: Solution

   .. doctest::

      >>> task = pt.corruption_task(ids, tok.vocab_size, 64, 32, rate=0.25, seed=1)
      >>> float(task.labels.mean())
      0.5

   Pass ``lm_weight=0.5`` to
   :func:`~generativeaikit.pretraining.systems.finetune.classification_loss` and measure the
   language-model loss on clean held-out Shakespeare after fine-tuning. The auxiliary
   loss keeps the trunk a language model, so it should forget less than without it.
   But it is computed on the fine-tuning windows, and half of them have a quarter of
   their characters replaced at random: the model is also being trained to predict
   noise. In GPT the task text was real text, so the auxiliary loss was pure language
   modelling; here it partly teaches the wrong distribution. Computing it on the real
   windows only (``labels == 0``) is the fix.

7. Masking more
---------------

From :doc:`/api/gallery/pretraining/objectives/plot_07_masked_lm`.

Only 15% of the positions carry a loss. Train the bidirectional model with ``rate=0.4``
and compare the held-out loss at 15% masking. Does masking more help at this scale?

.. dropdown:: Solution

   .. doctest::

      >>> batch = pt.mask_tokens(windows(ids, 32, 64, np.random.default_rng(0)), specials, rate=0.4, seed=0)
      >>> round(float((batch.targets != pt.IGNORE).mean()), 3)
      0.406
      >>> round(float((batch.inputs == specials.mask).mean()), 3)
      0.327

   At 40%, about 0.4 of the positions carry a loss and 0.8 of those are ``[MASK]``.
   Each step learns from 2.7 times as many targets, but each target has less context,
   so the task is harder. Train with ``rate=0.4`` and evaluate both models with
   ``rate=0.15`` on the same held-out batches, so the losses are comparable. Wettig et
   al. (2023) found 40% better than 15% for large BERT models; at 30k parameters the
   loss of context may weigh more, so the answer is the experiment's to give.

8. Text tokens only
-------------------

From :doc:`/api/gallery/pretraining/objectives/plot_08_span_corruption`.

The loss here is per target token, and a span of 8 has fewer sentinels to predict,
which are easy. Recompute the held-out loss on the hidden text tokens alone, ignoring
the sentinels. Does the ordering change?

.. dropdown:: Solution

   .. doctest::

      >>> batch = pt.span_corruption(windows(ids, 32, 4, np.random.default_rng(0)), specials, mean_span=8, seed=0)
      >>> batch.targets.shape
      (4, 33)
      >>> target = batch.targets[batch.targets != pt.IGNORE]
      >>> int(np.isin(target, specials.sentinels).sum()), int((~np.isin(target, specials.sentinels)).sum())
      (4, 20)

   Set the sentinel targets to ``pt.IGNORE`` before calling
   :func:`~generativeaikit.pretraining.systems.objectives.objective_loss`:
   ``np.where(np.isin(batch.targets, specials.sentinels), pt.IGNORE, batch.targets)``.
   Here a sixth of the targets are sentinels. A sentinel is predictable from the
   input (it is the next one in order), so including it lowers the average, more so
   for short spans, which have more sentinels per text token. On text tokens alone,
   shorter spans should look relatively better than in the example, because each hidden
   character has more context nearby.

9. A generator of noise
-----------------------

From :doc:`/api/gallery/pretraining/objectives/plot_09_electra`.

Replace the generator with uniform random tokens (no generator at all). Is the
discriminator's probe accuracy higher or lower, and does that say anything about
GLUE-style tasks?

.. dropdown:: Solution

   Uniform replacement, at the masking rate:

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> w = windows(ids, 32, 4, rng)
      >>> noisy = np.where(rng.random(w.shape) < 0.15, rng.integers(0, tok.vocab_size, w.shape), w)
      >>> replaced = noisy != w
      >>> replaced.shape
      (4, 32)

   Train the discriminator alone with ``nn.sigmoid`` and a binary cross-entropy on
   ``replaced``. Random characters are easy to spot, and the probe task here *is*
   random corruption, so the noise-trained discriminator may well probe higher: it was
   trained on exactly the probe's question. That is the warning in the example's
   caption. The point of the generator is to make the replacements plausible, so the
   discriminator must model the language to spot them; ELECTRA's ablation found a
   generator much better than uniform noise on GLUE. A probe that matches one
   objective's training task cannot rank objectives.

10. When memorization begins
----------------------------

From :doc:`/api/gallery/pretraining/data/plot_10_memorization`.

Extraction here is all-or-nothing on 12 characters. Use ``matched`` (the fraction
reproduced before the first error) instead of ``exact``: at which number of copies
does memorization *begin*?

.. dropdown:: Solution

   ``matched`` is per prompt, a number between 0 and 1:

   .. doctest::

      >>> m = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, 32, seed=0)
      >>> encoded = np.stack([tok.encode("abcdefghijklmnopqrstuvwx")] * 2)
      >>> result = pt.extraction(m, encoded[:, :12], encoded[:, 12:], 32)
      >>> result.matched.shape, result.exact.shape
      ((2,), (2,))

   In ``extraction_rates``, return ``result.matched.mean()`` instead of ``.rate``. A
   random letter is guessed correctly with probability about 1/26, so a model that has
   memorized nothing matches about 0.04 on average. Memorization begins at the first
   number of copies where ``matched`` rises clearly above that floor, which is earlier
   than where exact extraction first succeeds: partial memorization comes before
   verbatim recall, which is why Carlini et al. count near-verbatim matches as leaks
   too.

11. SP at a transferred rate
----------------------------

From :doc:`/api/gallery/pretraining/optim/plot_11_mup`.

Take the learning rate that is best for SP at width 32 and train SP at width 256 with
it. How much worse is it than SP's own optimum at 256, and than μP at 256 with its
width-32 optimum?

.. dropdown:: Solution

   A small sweep runs in a few seconds:

   .. doctest::

      >>> sweep = pt.mup_sweep(ids[:20_000], tok.vocab_size, [32, 64], [1e-3, 1e-2], "mup", steps=20)
      >>> sweep.losses.shape, sweep.best_lrs.shape
      ((2, 2), (2,))

   Run ``mup_sweep`` with the example's widths and rates for both parametrizations,
   then read off ``sp.losses[widths == 256, lrs == sp.best_lrs[0]]`` against
   ``sp.losses[widths == 256].min()`` and against
   ``mu.losses[widths == 256, lrs == mu.best_lrs[0]]``. The first difference is what
   tuning a small SP proxy costs you; under μP the second should be close to zero,
   because the optimum did not move. That is μTransfer: tune small, transfer for free.

12. SPM order
-------------

From :doc:`/api/gallery/pretraining/objectives/plot_12_fill_in_the_middle`.

The paper also trains the SPM order, ``[SUF] s [PRE] p [MID] m``. Write that
transformation and check whether a model trained on PSM can infill SPM rows. Then train
both models for 4x the steps: does prefix + suffix overtake prefix only?

.. dropdown:: Solution

   .. doctest::

      >>> specials.prefix, specials.suffix, specials.middle
      (85, 86, 87)

   A PSM row is ``[PRE] p [SUF] s [MID] m``; build SPM as
   ``np.concatenate([[specials.suffix], s, [specials.prefix], p, [specials.middle], m])``
   for the same split points. A PSM-trained model has never seen ``[SUF]`` first, so
   expect it to infill SPM rows poorly, worse than ignoring the suffix; Bavarian et al.
   train on both orders for that reason. The 4x run takes about 40 s, past the gallery
   budget, which is why the example stops earlier: watch whether the gap between
   prefix + suffix and prefix only turns in favour of the suffix as the model learns
   to use it.

13. A domain of noise
---------------------

From :doc:`/api/gallery/pretraining/data/plot_13_doremi`.

Add a fifth domain of uniformly random characters. What weight does DoReMi give it,
and why does the excess loss, not the loss itself, decide?

.. dropdown:: Solution

   One update with a fifth, noise domain whose excess loss is zero:

   .. doctest::

      >>> w = pt.doremi_update(np.full(5, 0.2), np.array([0.3, 0.05, 0.2, 0.1, 0.0]))
      >>> w.round(3)
      array([0.236, 0.184, 0.213, 0.193, 0.175])

   Random characters have the highest loss, :math:`\log V` per character, but the
   reference model has the same loss: no model can do better than uniform on noise. The
   excess loss is about zero, so the noise domain loses weight at every step, down to
   the smoothing floor. Weighting by the raw loss would do the opposite and spend most
   of the budget on text that cannot be learned. The excess loss asks "how much could
   the proxy still gain here?", which is zero for noise and for already-learned data.

14. Eight heads
---------------

From :doc:`/api/gallery/pretraining/objectives/plot_14_multi_token_prediction`.

Train with eight heads instead of four. Does the next-token loss change, and how many
tokens per pass does self-speculative decoding accept?

.. dropdown:: Solution

   .. doctest::

      >>> targets = pt.multi_token_targets(windows(ids, 40, 2, np.random.default_rng(0)), 8)
      >>> targets.inputs.shape, targets.targets.shape
      ((2, 32), (2, 32, 8))

   With ``n_future=8`` and windows of ``T + 8``, measured with the example's seeds:
   the next-token loss of the first head is 2.491, against 2.302 with one head and
   2.393 with four, and the heads' losses rise from 2.491 to 3.283 for eight steps
   ahead. Self-speculative decoding accepts 1.83 tokens per pass, against 1.78 with
   four heads. The extra heads share the trunk's capacity, which at 30k parameters is
   scarce, so the first head pays; and the far heads are rarely right, so they add
   little to the accepted length. Gloeckle et al. saw the benefit grow with model size.

15. Exponential cooldown
------------------------

From :doc:`/api/gallery/pretraining/schedules/plot_15_wsd`.

Hu et al. found an exponential cooldown works too. Replace the linear cooldown with
:math:`\eta\,0.5^{(t - S)/\tau}` and find a :math:`\tau` that matches the linear one.

.. dropdown:: Solution

   Match the area under the cooldown, the mean rate over its last 100 steps:

   .. doctest::

      >>> S, total = 900, 1000
      >>> linear = np.mean([pt.wsd(s, 1.0, total, decay=0.1) for s in range(S, total)])
      >>> exponential = np.mean([0.5 ** ((s - S) / 50) for s in range(S, total)])
      >>> round(float(linear), 3), round(float(exponential), 3)
      (0.505, 0.545)

   A half-life of about 45 steps matches the mean rate, but the exponential ends at
   about a fifth of the peak rather than at zero. The final rate matters: much of the
   cooldown's gain comes from the last, smallest steps, which average out the noise. So
   match the area with a shorter :math:`\tau` plus a final linear ramp to zero, or
   compare the losses directly: a :math:`\tau` that ends lower is likely to win even at
   a smaller area.

16. Exact orthogonalization
---------------------------

From :doc:`/api/gallery/pretraining/optim/plot_16_muon`.

Replace Newton–Schulz by the exact :math:`UV^\top` from an SVD. Is the training curve
any better, and how much slower is each step?

.. dropdown:: Solution

   .. doctest::

      >>> G = np.random.default_rng(0).normal(size=(32, 32))
      >>> U, _, Vt = np.linalg.svd(G)
      >>> bool(np.allclose(np.linalg.svd(U @ Vt, compute_uv=False), 1))
      True
      >>> s = np.linalg.svd(pt.newton_schulz(G), compute_uv=False)
      >>> bool(0.6 < s.min() and s.max() < 1.2)
      True

   The quintic iteration is deliberately inexact: its coefficients are tuned to push
   every singular value into about 0.7 to 1.2 in five steps rather than to converge to
   1. Muon's authors found that this does not hurt training. On a 32 by 32 matrix in
   NumPy, 200 SVDs took 16 ms and 200 Newton–Schulz calls 9 ms, so the SVD is about
   twice as slow here; on a GPU, with large matrices and low precision, the gap is far
   larger, because Newton–Schulz is only matrix products. Expect the two training
   curves to be close.

17. Seeds
---------

From :doc:`/api/gallery/pretraining/objectives/plot_17_objectives_at_equal_compute`.

The ranking is for one seed, one probe task and one budget. Rerun with three model
seeds and report each objective's mean and spread: which gaps are larger than the
spread?

.. dropdown:: Solution

   The seed changes the initialization, and the batch order separately:

   .. doctest::

      >>> a = pt.TinyTransformer(specials.size, 32, 2, 4, 48, seed=0)
      >>> b = pt.TinyTransformer(specials.size, 32, 2, 4, 48, seed=1)
      >>> bool(np.allclose(a.parameters()[0].data, b.parameters()[0].data))
      False

   Pass ``seed`` through ``model()`` and to ``np.random.default_rng`` in the training
   loop, keep the probe tasks fixed, and collect a table of objectives by seeds. Report
   the mean and the standard deviation (or the range, with three seeds). The example
   already shows the ranking is not stable: at 400 steps masked LM led and
   fill-in-the-middle was second. Gaps of 0.01 to 0.02 between the leading objectives
   are unlikely to survive, while the gap to the random network (more than 0.04 for
   every objective) should. Raffel et al. ran each of T5's comparisons with several
   seeds for the same reason.
