Exercises: generativeaikit.pretraining
======================================

.. include:: /_generated/nav/pretraining.rst

One exercise per gallery example, numbered like the examples. The history is told in
:doc:`/history/pretraining_breakthroughs`. Each solution has a short doctest that checks
the mechanism the exercise turns on, and prose on how to run the full experiment. Where
the prose quotes numbers, they were measured with the example's own seeds; elsewhere it
says what to look for, because at this size the answer can change with the seed.

The doctests share this setup:

.. doctest::

   >>> from generativeaikit import datasets
   >>> from generativeaikit import neural as nn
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

18. Glorot's weights
--------------------

From :doc:`/api/gallery/pretraining/transfer/plot_18_greedy_layerwise`.

Give the five-layer sigmoid network Glorot's initial weights, uniform in
:math:`\pm 4\sqrt{6/(n_\mathrm{in} + n_\mathrm{out})}`. Does it still need pretraining?

.. dropdown:: Solution

   Compare the gradient that reaches the first layer, before any training:

   .. doctest::

      >>> digits = datasets.digits(32, size=8, seed=0)
      >>> x = digits.images.reshape(32, -1)
      >>> x = (x - x.min()) / (x.max() - x.min())
      >>> norms = []
      >>> for glorot in (False, True):
      ...     net = pt.DeepSigmoidNet([64] + [64] * 5 + [10], seed=0)
      ...     rng = np.random.default_rng(0)
      ...     for layer in net.hidden:
      ...         if glorot:
      ...             bound = 4 * np.sqrt(6 / sum(layer.weight.shape))
      ...             layer.weight.data = rng.uniform(-bound, bound, layer.weight.shape)
      ...     nn.cross_entropy(net(x), digits.labels).backward()
      ...     norms.append(np.linalg.norm(net.hidden[0].weight.grad))
      >>> bool(norms[1] > 50 * norms[0])
      True

   It does not. In the full example the first-layer gradient of the five-layer network
   grows from 4.4e-5 to 9.2e-3, and the accuracy from random weights is 0.993, against
   0.720 for the network pretrained from the old weights. Pretraining had mostly been
   repairing the initialization. This is what Glorot and Bengio showed in 2010, and it is
   why greedy pretraining disappeared from supervised learning within a few years.

19. A louder loss
-----------------

From :doc:`/api/gallery/pretraining/optim/plot_19_lars_lamb`.

Multiply the loss by 100 and take one step with SGD and with LARS. How much does each
layer move, relative to its weights?

.. dropdown:: Solution

   .. doctest::

      >>> batch = pt.causal_lm(windows(ids, 33, 16, np.random.default_rng(0)))
      >>> def movement(make, scale):
      ...     net = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, 32, seed=0)
      ...     before = [p.data.copy() for p in net.parameters()]
      ...     opt = make(net.parameters())
      ...     (pt.objective_loss(net, batch) * scale).backward()
      ...     opt.step()
      ...     return np.array([
      ...         np.linalg.norm(p.data - w) / np.linalg.norm(w)
      ...         for p, w in zip(net.parameters(), before) if w.any()
      ...     ])
      >>> sgd = [movement(lambda p: nn.SGD(p, lr=0.1), c) for c in (1, 100)]
      >>> lars = [movement(lambda p: pt.LARS(p, lr=10), c) for c in (1, 100)]
      >>> bool(np.allclose(sgd[1], 100 * sgd[0], rtol=1e-6))
      True
      >>> bool(np.allclose(lars, 0.01, rtol=1e-3))
      True

   With SGD the layers move by between 0.02% and 12.5% of their own size, and by a
   hundred times as much with the larger loss, which destroys the network. With LARS
   every layer moves by 1% in both cases: the learning rate times the trust coefficient,
   10 × 0.001. LARS keeps the direction of each layer's gradient and discards its size,
   so one learning rate suits every layer.

20. Waiting for a mask
----------------------

From :doc:`/api/gallery/pretraining/objectives/plot_20_roberta_dynamic_masking`.

After how many readings of a window has every character been masked at least once with
probability 1/2, if 15% are masked each time and the window has 32 characters? What
fraction is never a target with one fixed mask?

.. dropdown:: Solution

   One character escapes :math:`n` independent masks with probability :math:`0.85^n`, so
   all 32 have been masked with probability :math:`(1 - 0.85^n)^{32}`:

   .. doctest::

      >>> n = np.arange(1, 60)
      >>> covered = (1 - 0.85**n) ** 32
      >>> int(n[covered >= 0.5][0])
      24
      >>> print(f"{0.85:.1%} {0.85**10:.1%}")
      85.0% 19.7%

   It takes 24 readings. One fixed mask never asks about 85% of the characters, however
   long the training, and ten fixed masks still leave out 19.7%. Dynamic masking leaves
   out none in the end, which matters most when a small corpus is read many times.

21. What the mask gives away
----------------------------

From :doc:`/api/gallery/pretraining/objectives/plot_21_denoisers`.

BART masks a span of any length with one token, and T5 and BERT mark every span or every
character. What does a model have to work out with text infilling that the other two give
away? Mask one window both ways and compare lengths.

.. dropdown:: Solution

   .. doctest::

      >>> window = windows(ids, 32, 1, np.random.default_rng(1))
      >>> bert = pt.mask_tokens(window, specials, seed=0).inputs.shape[1]
      >>> t5 = pt.span_corruption(window, specials, seed=0).inputs.shape[1]
      >>> bart = pt.text_infilling(window, specials, seed=0).inputs.shape[1]
      >>> bert, bert < t5 < bart
      (32, True)

   BERT keeps all 32 positions, so the number of missing characters is visible. T5 hides
   the length of a span, but its numbered sentinels say which gap each part of the answer
   belongs to, and the target holds only the missing text: about 35 tokens in all. BART
   also has spans of length zero, where a mask stands for nothing, and its target is the
   whole window, so input and target take 57 or 58 tokens. The model must decide how much
   is missing, possibly nothing, and rewrite the rest without errors. That is closer to
   generating text, and it costs more computation per masked character.

22. How much to keep
--------------------

From :doc:`/api/gallery/pretraining/data/plot_22_web_filtering`.

The perplexity filter keeps the best 40%, which is the true share of prose. Nobody knows
that share for a real crawl. Keep 20% and 80% instead: what fraction of the kept
documents is prose, and how much of the prose is lost?

.. dropdown:: Solution

   A smaller crawl shows the same trade:

   .. doctest::

      >>> web = pt.web_documents(300, junk=0.6, seed=0)
      >>> reader = datasets.CharTokenizer.from_text(
      ...     datasets.shakespeare("train") + datasets.shakespeare("val") + "0123456789"
      ... )
      >>> trusted = reader.encode(datasets.shakespeare("val"))
      >>> lm = pt.NGramPerplexity(trusted[: len(trusted) // 2], reader.vocab_size, order=4)
      >>> perplexity = np.array([lm.perplexity(reader.encode(text)) for text in web.texts])
      >>> keep = [perplexity <= np.quantile(perplexity, q) for q in (0.2, 0.4, 0.8)]
      >>> purity = [web.is_prose[k].mean() for k in keep]
      >>> recall = [k[web.is_prose].mean() for k in keep]
      >>> bool(purity[0] > purity[1] > purity[2]), bool(recall[0] < recall[1] < recall[2])
      (True, True)

   On the 2000 documents of the example:

   ========== ============ =========== =============
   Kept       Prose in it  Prose lost  Held-out loss
   ========== ============ =========== =============
   20%        83%          59%         2.620
   40%        70%          30%         2.687
   80%        50%          0%          2.714
   everything 40%          0%          2.761
   ========== ============ =========== =============

   The strictest filter wins here because the training budget is fixed and small: 400
   steps do not exhaust even the smallest set. With a longer run the model would reread
   the same 400 documents, and the lost prose would start to cost. The best threshold
   therefore depends on the budget, and FineWeb and DataComp-LM chose theirs by training
   models at several.

23. Learning or recognizing
---------------------------

From :doc:`/api/gallery/pretraining/transfer/plot_23_few_shot`.

Is the model learning a new task, or recognizing an old one? Test the best possible
reader of these 16 rules on documents drawn from 16 *other* rules. What does that say
about a model pretrained on this family?

.. dropdown:: Solution

   .. doctest::

      >>> known, new = pt.task_family(16, 8, seed=0), pt.task_family(16, 8, seed=1)
      >>> for rules in (known, new):
      ...     documents = pt.few_shot_documents(4000, 5, rules, seed=99)
      ...     ceiling = pt.few_shot_ceiling(documents, known)
      ...     print(bool(ceiling[-1] > 0.95), bool(ceiling[-1] < 0.2))
      True False
      False True

   The reader that knows the 16 rules goes from 0.27 to 1.00 on them and stays at chance,
   1/8, on the others: it recognizes rules and cannot learn one. The largest model of the
   example does a little better on the new rules, from 0.11 without examples to 0.30
   after five. That is close to guessing among the answers not used yet (1/3 after five
   examples), so what it carried over is that answers do not repeat.
   Whether large models learn from the examples in the prompt or only locate a task they
   met in pretraining is the same question, and it is harder there, because nobody can
   list the tasks in the corpus.

24. The price of adapting
-------------------------

From :doc:`/api/gallery/pretraining/transfer/plot_24_domain_adaptive`.

What does adaptation cost? Measure the next-character loss on Shakespeare before and
after 300 steps on sums.

.. dropdown:: Solution

   A shorter run already shows it:

   .. doctest::

      >>> from generativeaikit.pretraining.utils import domain_texts
      >>> sums = domain_texts(1000, seed=0)["arithmetic"]
      >>> both = datasets.CharTokenizer.from_text(datasets.shakespeare("train") + sums)
      >>> plays, sums = both.encode(datasets.shakespeare("train")), both.encode(sums)
      >>> model = pt.TinyTransformer(both.vocab_size, 32, 2, 4, 32, seed=0)
      >>> check = pt.causal_lm(windows(plays, 33, 64, np.random.default_rng(9)))
      >>> losses = []
      >>> for text in (plays, sums):
      ...     opt, rng = nn.AdamW(model.parameters(), lr=3e-3), np.random.default_rng(0)
      ...     for _ in range(100):
      ...         opt.zero_grad()
      ...         batch = pt.causal_lm(windows(text, 33, 16, rng))
      ...         pt.objective_loss(model, batch).backward()
      ...         opt.step()
      ...     losses.append(pt.objective_loss(model, check).item())
      >>> bool(losses[1] > losses[0] + 1)
      True

   In the full example the loss on sums falls from 9.03 to 1.77, and the loss on
   Shakespeare rises from 2.33 to 4.58, which is worse than guessing uniformly among the
   84 characters of Shakespeare (:math:`\ln 84 = 4.43`). This is catastrophic forgetting.
   It does not matter if the adapted model only ever sees the new domain. Otherwise, mix
   some of the original text into the adaptation batches, or adapt a small set of added
   weights and keep the original model.

25. Fooling the marker
----------------------

From :doc:`/api/gallery/pretraining/data/plot_25_tinystories`.

Write a text that gets full marks from :func:`~generativeaikit.pretraining.grade_story`
and is not a story. What does that mean for a model trained to maximize the marks?

.. dropdown:: Solution

   .. doctest::

      >>> text = "Once there was a cat named Tom. " + "Tom was sad. Tom was happy. " * 3
      >>> pt.grade_story(text)
      StoryGrade(spelling=1.0, grammar=1.0, consistency=1.0)

   Every word is spelled correctly, every sentence fits a template and the name never
   changes, but nothing happens. The marks measure what is easy to check, not what makes a
   story. They are useful for comparing models that were trained on stories. A model
   trained to maximize them would find texts like this one, which is reward hacking. The
   GPT-4 marker of the paper is much harder to fool, but the same warning applies.

26. How many micro-batches
--------------------------

From :doc:`/api/gallery/pretraining/parallelism/plot_26_parallelism`.

A pipeline has 8 stages. How many micro-batches keep it busy at least 90% of the time? If
the batch has 32 rows, what limits that choice?

.. dropdown:: Solution

   :math:`M / (M + 7) \ge 0.9` gives :math:`M \ge 63`.

   .. doctest::

      >>> next(m for m in range(1, 200) if pt.pipeline_utilization(8, m) >= 0.9)
      63
      >>> round(pt.pipeline_utilization(8, 32), 2)
      0.82

   A micro-batch holds at least one row, so a batch of 32 allows at most 32 of them, and
   the pipeline is busy at most 82% of the time. To do better, use a larger batch or fewer
   stages. Very small micro-batches also use each device poorly, which this count of
   clock ticks does not show.

27. Contexts of one token
-------------------------

From :doc:`/api/gallery/pretraining/objectives/plot_27_xlnet`.

The order changes what each token is conditioned on. For a sequence of :math:`T` tokens,
how many different contexts can one token be predicted from across all orders, and how
many under a left-to-right model?

.. dropdown:: Solution

   The context is the set of tokens that come earlier in the order. Any subset of the
   other :math:`T - 1` tokens can come first, so there are :math:`2^{T-1}` contexts,
   against a single one from left to right. Counting them from the masks for
   :math:`T = 5`:

   .. doctest::

      >>> from itertools import permutations
      >>> seen = set()
      >>> for order in permutations(range(5)):
      ...     _, query = pt.permutation_masks(np.array(order))
      ...     seen.add(tuple(bool(visible) for visible in ~query[2]))
      >>> len(seen)
      16

   One set of weights has to answer all of these questions, which makes the task harder
   than left-to-right prediction.

28. An unbiased variance
------------------------

From :doc:`/api/gallery/pretraining/data/plot_28_model_collapse`.

Use the unbiased variance estimate, with :math:`n - 1` in the denominator, so that
:math:`\mathbb{E}[\sigma_t^2] = \sigma^2` at every generation. Does this prevent collapse?
Look at the median over runs as well as the mean.

.. dropdown:: Solution

   No. Each generation multiplies the variance by a random factor of mean 1. The mean of
   the product stays at 1, but the mean of its *logarithm* falls by about
   :math:`1/(n-1)` per generation, so a typical run still shrinks to zero:

   .. doctest::

      >>> n, rng = 50, np.random.default_rng(0)
      >>> variance = np.ones(2000)
      >>> for _ in range(101):
      ...     x = rng.normal(0.0, np.sqrt(variance)[:, None], (2000, n))
      ...     variance = x.var(axis=1, ddof=1)
      >>> bool(np.median(variance) < 0.2)
      True

   The mean is carried by a few runs whose variance grew, which is why an average over
   2000 runs is still noisy. The cause is the finite sample at each generation, not the
   bias of the estimator. Keeping the real data removes it.

29. Rehearsal
-------------

From :doc:`/api/gallery/pretraining/transfer/plot_29_elastic_weight_consolidation`.

Rehearsal is the simple alternative: mix some of the old text into the new batches.
Continue with a quarter of each batch drawn from the plays. How does it compare with EWC,
and when can it not be used?

.. dropdown:: Solution

   Draw 12 windows from the sums and 4 from the plays at each step:

   .. doctest::

      >>> plays = tok.decode(ids[:5000])
      >>> sums = "12+30=42. 7+5=12. 40+41=81. " * 20
      >>> both = generativeaikit.datasets.CharTokenizer.from_text(plays + sums)
      >>> old, new = both.encode(plays), both.encode(sums)
      >>> rng = np.random.default_rng(0)
      >>> mixed = np.concatenate([windows(new, 33, 12, rng), windows(old, 33, 4, rng)])
      >>> pt.causal_lm(mixed).inputs.shape
      (16, 32)

   With the example's settings this ends at 2.07 nats per character on the plays and 1.72
   on the sums. EWC at :math:`\lambda = 0.3` reaches 2.22 and 1.75, so rehearsal is better
   on both: a few real windows say more about the old task than a diagonal quadratic
   around one point. It needs the old data, though, which may be private, deleted or never
   released with the model. EWC needs only the old weights and one number per weight.

30. A soup of strangers
-----------------------

From :doc:`/api/gallery/pretraining/optim/plot_30_weight_averaging`.

Train two models from *different* initial weights and average them. What is the loss of the
average, and why does a soup need a shared starting point?

.. dropdown:: Solution

   Two models with the example's architecture, trained for 400 steps at learning rate
   0.003 from seeds 0 and 1, each reach 2.45 nats per character. Their average has a loss
   of 3.26. Hidden units can be reordered without changing what a network computes, so unit
   5 of one model has no reason to match unit 5 of the other:

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> x, W1, W2 = rng.normal(size=(4, 3)), rng.normal(size=(3, 8)), rng.normal(size=(8, 2))
      >>> def mlp(w):
      ...     return np.maximum(x @ w["W1"], 0) @ w["W2"]
      >>> a = {"W1": W1, "W2": W2}
      >>> shuffled = rng.permutation(8)
      >>> b = {"W1": W1[:, shuffled], "W2": W2[shuffled]}
      >>> bool(np.allclose(mlp(a), mlp(b), rtol=1e-6))
      True
      >>> bool(np.allclose(mlp(a), mlp(pt.average_states([a, b])), rtol=1e-6))
      False

   Copies that start from the same pretrained weights keep their units aligned and stay in
   one low-loss region, where the average is as good as, or better than, its ingredients.
