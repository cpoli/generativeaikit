Pretraining: breakthroughs
==========================

.. include:: /_generated/nav/pretraining.rst

.. epigraph::

   "We present two approaches that use unlabeled data to improve sequence
   learning with recurrent networks."
   -- Andrew M. Dai and Quoc V. Le, 2015

   "Our goal is to learn a universal representation that transfers with little
   adaptation to a wide range of tasks."
   -- Radford, Narasimhan, Salimans and Sutskever, 2018

A language model is pretrained once, on a large amount of unlabelled text, and then
adapted many times. This page follows the decade of ideas behind that recipe, in three
strands that keep crossing.

The first strand is *what to predict*. Dai and Le showed that pretraining a recurrent
network as a language model helps a classifier trained afterwards. GPT made the
pretrained Transformer the default starting point. BERT, T5, ELECTRA,
fill-in-the-middle and multi-token prediction then changed the objective while keeping
the network.

The second strand is *how to optimize*: cosine restarts, warmup for large batches,
mixed precision with loss scaling, ULMFiT's careful fine-tuning, μP's learning rates
that transfer across widths, warmup-stable-decay schedules and the Muon optimizer.

The third strand is *what to train on*: repeated text is memorized verbatim, so
deduplicate it, and the mixture of domains can be learned rather than set by hand.

Every objective here is a *collator* (a function from a window of text to inputs and
targets) plus a loss, applied to one small Transformer,
:class:`~generativeaikit.pretraining.systems.model.TinyTransformer`, so they can be compared at
equal compute (:doc:`the last example </api/gallery/pretraining/objectives/plot_17_objectives_at_equal_compute>`).
The examples train models of about 30k parameters for a few hundred to two thousand
steps on the bundled Shakespeare, so they show mechanisms and the shape of curves, not
benchmark scores.

ELMo (Peters et al., 2018) is not on this page. Its contribution was contextual
features from a deep bidirectional LSTM, and :mod:`generativeaikit.recurrent` covers the LSTM.
The objectives comparison takes its place.

.. contents:: Timeline
   :local:
   :depth: 1

2015 -- Semi-supervised sequence learning: pretrain, then fine-tune
--------------------------------------------------------------------

Labelled text is scarce and unlabelled text is not. Dai and Le first trained an LSTM
as a language model (or a sequence autoencoder) on unlabelled text, then used its
weights to start a classifier:

.. math::

   \theta_0 = \arg\min_\theta\; -\sum_t \log p_\theta(x_t \mid x_{<t}),
   \qquad \theta^\star = \arg\min_{\theta \text{ from } \theta_0}\; \mathcal{L}_\text{task}(\theta).

Starting from pretrained weights made training more stable and improved accuracy on
sentiment and topic classification, most of all when labels were few.

*Implementation:* :func:`~generativeaikit.pretraining.systems.objectives.causal_lm` pretraining
of a :class:`~generativeaikit.pretraining.systems.model.TinyTransformer` (not an LSTM), then a
:class:`~generativeaikit.pretraining.systems.finetune.Classifier` fine-tuned on 64 labelled
windows of the synthetic task from
:func:`~generativeaikit.pretraining.systems.finetune.corruption_task`: is this window real
Shakespeare, or are a quarter of its characters random?

*References:* A. M. Dai and Q. V. Le, "Semi-supervised sequence learning", *NeurIPS*,
2015.

.. minigallery:: ../../examples/pretraining/transfer/plot_01_pretrain_then_finetune.py

2016 -- SGDR: cosine annealing with warm restarts
-------------------------------------------------

Loshchilov and Hutter decayed the learning rate along half a cosine and then restarted
it at its peak, with each period :math:`T_i` longer than the last:

.. math::

   \eta_t = \eta_\text{min} + \tfrac{1}{2}(\eta_\text{max} - \eta_\text{min})
   \bigl(1 + \cos(\pi\, T_\text{cur} / T_i)\bigr).

Each restart leaves a good model just before it (a *snapshot*), so one run gives
usable models at several budgets. The single cosine decay, without restarts, became
the standard pretraining schedule.

*Implementation:* :func:`~generativeaikit.pretraining.systems.schedules.sgdr`, a pure function of
the step, compared with a constant rate on Shakespeare.

*References:* I. Loshchilov and F. Hutter, "SGDR: stochastic gradient descent with warm
restarts", *ICLR*, 2017 (arXiv 1608.03983, 2016).

.. minigallery:: ../../examples/pretraining/schedules/plot_02_sgdr.py

2017 -- Mixed-precision training and loss scaling
-------------------------------------------------

Half precision (float16) halves memory and is much faster on modern hardware, but it
cannot hold numbers below about :math:`6\times 10^{-8}`, and many gradients are
smaller than that. Micikevicius et al. kept a float32 master copy of the weights, ran
the forward and backward passes in float16, and multiplied the loss by a scale
:math:`S` before the backward pass, so small gradients survive. The gradients are
divided by :math:`S` again before the update:

.. math::

   g = \frac{1}{S}\, \nabla_\theta \bigl(S \cdot \mathcal{L}\bigr)_\text{fp16},
   \qquad S \leftarrow \begin{cases} S/2 & \text{if } g \text{ overflowed (skip the step)}, \\
   2S & \text{after } N \text{ clean steps}. \end{cases}

*Implementation:* :func:`~generativeaikit.pretraining.systems.precision.to_float16` rounds the
activations and gradients through NumPy's float16, and
:func:`~generativeaikit.pretraining.systems.precision.mixed_precision_train` with a
:class:`~generativeaikit.pretraining.systems.precision.LossScaler` keeps the float64 master
weights. The example shows gradients underflowing without scaling, then the dynamic
scaler's skipped steps and recovery. There is no speed-up here, only the numerics.

*References:* P. Micikevicius et al., "Mixed precision training", *ICLR*, 2018 (arXiv
1710.03740, 2017).

.. minigallery:: ../../examples/pretraining/precision/plot_03_mixed_precision.py

2017 -- Linear scaling and warmup for large batches
---------------------------------------------------

Goyal et al. trained ImageNet in an hour with minibatches of 8192 images. Two rules
made it work: scale the learning rate with the batch, and ramp it up linearly over the
first steps, while the network changes fastest:

.. math::

   \eta(B) = \eta_0 \frac{B}{B_0}, \qquad
   \eta_t = \eta(B)\,\min\!\bigl(1, t / t_\text{warm}\bigr).

Warmup is now in almost every Transformer schedule.

*Implementation:* :func:`~generativeaikit.pretraining.systems.schedules.linear_scaling` and
:func:`~generativeaikit.pretraining.systems.schedules.goyal_warmup` with SGD on the Shakespeare
Transformer, where the scaled rate without warmup diverges and the same rate with
warmup trains.

*References:* P. Goyal et al., "Accurate, large minibatch SGD: training ImageNet in 1
hour", arXiv 1706.02677, 2017.

.. minigallery:: ../../examples/pretraining/schedules/plot_04_large_batch_warmup.py

2018 -- ULMFiT: discriminative fine-tuning and slanted triangular rates
-----------------------------------------------------------------------

Fine-tuning a pretrained language model with one large learning rate destroys what it
learned (*catastrophic forgetting*). Howard and Ruder gave lower layers smaller rates,
:math:`\eta^{(l-1)} = \eta^{(l)} / 2.6`, and used a schedule that rises quickly and
decays slowly:

.. math::

   \eta_t = \eta_\text{max} \frac{1 + p\,(r - 1)}{r}, \qquad
   p = \begin{cases} t / c & t < c, \\ 1 - \dfrac{t - c}{c\,(1/\kappa - 1)} & t \ge c, \end{cases}

with :math:`c = \kappa T` the cut and :math:`r` the ratio of the peak to the lowest
rate.

*Implementation:* :func:`~generativeaikit.pretraining.systems.finetune.discriminative_optimizer`
(an :class:`~generativeaikit.pretraining.systems.optim.OptimizerGroup` with one AdamW per layer)
and :func:`~generativeaikit.pretraining.systems.schedules.slanted_triangular`. The example
measures the classifier's accuracy and the language-model loss after fine-tuning. It
leaves out gradual unfreezing and the AWD-LSTM.

*References:* J. Howard and S. Ruder, "Universal language model fine-tuning for text
classification", *ACL*, 2018.

.. minigallery:: ../../examples/pretraining/transfer/plot_05_ulmfit.py

2018 -- GPT: generative pretraining of a Transformer
----------------------------------------------------

Radford et al. pretrained a 12-layer Transformer decoder as a language model on books,
then fine-tuned it on each task with the language-model loss kept as an auxiliary
term:

.. math::

   \mathcal{L} = \mathcal{L}_\text{task} + \lambda\, \mathcal{L}_\text{LM},
   \qquad \mathcal{L}_\text{LM} = -\sum_t \log p_\theta(x_t \mid x_{<t}).

The same pretrained network improved the state of the art on nine of twelve tasks.
The paper also measured *zero-shot* behaviour: how well the pretrained model did on a
task before any fine-tuning, which grew steadily during pretraining.

*Implementation:* :func:`~generativeaikit.pretraining.systems.finetune.classification_loss` with
``lm_weight`` for the auxiliary term. The zero-shot measurement is the language model's
own likelihood ranking of real against corrupted windows, tracked during pretraining.

*References:* A. Radford, K. Narasimhan, T. Salimans and I. Sutskever, "Improving
language understanding by generative pre-training", OpenAI technical report, 2018.

.. minigallery:: ../../examples/pretraining/transfer/plot_06_generative_pretraining.py

2018 -- BERT: masked language modelling
---------------------------------------

A left-to-right model never sees the right context. Devlin et al. hid 15% of the
tokens and trained a bidirectional encoder to restore them. Of the chosen positions,
80% become ``[MASK]``, 10% a random token and 10% stay unchanged:

.. math::

   \mathcal{L}_\text{MLM} = -\sum_{i \in M} \log p_\theta\bigl(x_i \mid \tilde x\bigr),
   \qquad |M| \approx 0.15\, T.

*Implementation:* :func:`~generativeaikit.pretraining.systems.objectives.mask_tokens` with the
special tokens of :func:`~generativeaikit.pretraining.systems.model.special_tokens`, on a
non-causal :class:`~generativeaikit.pretraining.systems.model.TinyTransformer`. The example
compares the held-out masked-token loss of a bidirectional and a left-to-right model.
It leaves out next-sentence prediction.

*References:* J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, "BERT: pre-training of
deep bidirectional transformers for language understanding", *NAACL*, 2019 (arXiv
1810.04805, 2018).

.. minigallery:: ../../examples/pretraining/objectives/plot_07_masked_lm.py

2019 -- T5: span corruption and a systematic study of objectives
----------------------------------------------------------------

Raffel et al. cast every task as text to text and compared pretraining objectives,
architectures and data at a fixed budget. Their choice was *span corruption*: drop
contiguous spans of about 15% of the tokens, replace each by a sentinel, and train the
model to output the sentinels followed by the text they hid,

.. math::

   \text{the } \langle s_0\rangle \text{ sat on } \langle s_1\rangle
   \;\longmapsto\; \langle s_0\rangle\ \text{cat}\ \langle s_1\rangle\ \text{the mat}.

Longer spans make inputs and targets shorter, so each step is cheaper.

*Implementation:* :func:`~generativeaikit.pretraining.systems.objectives.span_corruption`
(spans from :func:`~generativeaikit.pretraining.systems.objectives.random_spans`) on one
decoder-only network that reads the corrupted input and then predicts the target,
rather than T5's encoder-decoder. The equal-compute comparison of six objectives
follows T5's study on a small scale.

*References:* C. Raffel et al., "Exploring the limits of transfer learning with a
unified text-to-text transformer", *JMLR* 21(140), 2020 (arXiv 1910.10683, 2019).

.. minigallery:: ../../examples/pretraining/objectives/plot_08_span_corruption.py
   ../../examples/pretraining/objectives/plot_17_objectives_at_equal_compute.py

2020 -- ELECTRA: replaced-token detection
-----------------------------------------

Masked language modelling learns from only 15% of the positions. Clark et al. let a
small masked LM (the generator) fill the masks with plausible tokens, and trained the
main network (the discriminator) to say, at *every* position, whether the token was
replaced:

.. math::

   \mathcal{L} = \mathcal{L}_\text{MLM}(\theta_G)
   + \lambda \sum_{t=1}^{T} \operatorname{BCE}\bigl(D_\theta(\tilde x)_t,\ \mathbf{1}[\tilde x_t \ne x_t]\bigr),
   \qquad \lambda = 50.

The generator works best at a quarter to a half of the discriminator's width: a
generator that is too good leaves little to detect.

*Implementation:* :func:`~generativeaikit.pretraining.systems.objectives.electra_loss`, returning
an :class:`~generativeaikit.pretraining.systems.objectives.ElectraLoss`. Features are compared
with a linear probe (:func:`~generativeaikit.pretraining.systems.finetune.linear_probe`) on the
corruption task, which happens to resemble the discriminator's own job; the paper's
evidence is on GLUE.

*References:* K. Clark, M.-T. Luong, Q. V. Le and C. D. Manning, "ELECTRA: pre-training
text encoders as discriminators rather than generators", *ICLR*, 2020.

.. minigallery:: ../../examples/pretraining/objectives/plot_09_electra.py

2021 -- Duplicated data, verbatim memorization and deduplication
----------------------------------------------------------------

Carlini et al. extracted hundreds of verbatim training sequences from GPT-2 by
prompting it. Lee et al. found long repeated substrings throughout the standard
corpora and removed every repeat of 50 tokens or more (*ExactSubstr*, with a suffix
array). The deduplicated models emitted memorized text about ten times less often and
trained no worse. Kandpal et al. then measured how steeply extraction grows with the
number of copies:

.. math::

   \text{extraction rate}(c) = \Pr\bigl[\operatorname{greedy}(x_{1:k}) = x_{k+1:2k}
   \;\big|\; x \text{ appears } c \text{ times}\bigr].

*Implementation:* :func:`~generativeaikit.pretraining.systems.memorization.insert_copies` plants
random 24-letter secrets 1 to 64 times in Shakespeare,
:func:`~generativeaikit.pretraining.systems.memorization.extraction` measures greedy extraction,
and :func:`~generativeaikit.pretraining.systems.memorization.dedup_exact` removes repeats with a
hash of every window rather than a suffix array. Differential privacy, the principled
defence, is in cybersecuritykit's ``privacy``.

*References:* K. Lee et al., "Deduplicating training data makes language models
better", *ACL*, 2022 (arXiv 2107.06499, 2021); N. Carlini et al., "Extracting training
data from large language models", *USENIX Security*, 2021; N. Kandpal, E. Wallace and
C. Raffel, "Deduplicating training data mitigates privacy risks in language models",
*ICML*, 2022.

.. minigallery:: ../../examples/pretraining/data/plot_10_memorization.py

2022 -- μP: hyperparameters that transfer across width
------------------------------------------------------

In the standard parametrization the best learning rate shifts as a network widens, so
a rate tuned on a small model is wrong for a large one. Yang et al. derived the
*maximal update parametrization*, which rescales the initialization, the output
multiplier and the per-layer learning rates with the width :math:`n` so that every
layer's update stays the same size. For Adam, relative to a base width :math:`n_0`:

.. math::

   \eta_\text{hidden} = \eta\, \frac{n_0}{n}, \qquad
   f(x) = \frac{n_0}{n}\, W_\text{out}\, h(x), \qquad W_\text{out} = 0 \text{ at initialization}.

The best rate found at a small width is then the best at every width (*μTransfer*).
The paper tuned a 40M-parameter proxy and transferred its hyperparameters to GPT-3
6.7B.

*Implementation:* :class:`~generativeaikit.pretraining.systems.mup.CharMLP` (a character MLP,
not a Transformer) under ``"sp"`` and ``"mup"``, with
:class:`~generativeaikit.pretraining.systems.optim.ScaledAdam` for the per-layer rates and
:func:`~generativeaikit.pretraining.systems.mup.mup_sweep` for the width and learning-rate grid.

*References:* G. Yang et al., "Tensor programs V: tuning large neural networks via
zero-shot hyperparameter transfer", arXiv 2203.03466, 2022.

.. minigallery:: ../../examples/pretraining/optim/plot_11_mup.py

2022 -- Fill-in-the-middle
--------------------------

A code model is often asked to complete a hole, with code on both sides. Bavarian et
al. kept the left-to-right model and changed only the data: split a document into a
prefix, a middle and a suffix, then move the middle to the end behind sentinel tokens,

.. math::

   (p, m, s) \;\longmapsto\; \langle\text{PRE}\rangle\, p\, \langle\text{SUF}\rangle\, s\,
   \langle\text{MID}\rangle\, m,

for half of the training documents. The model learned to infill and lost almost
nothing at ordinary left-to-right prediction (*FIM-for-free*).

*Implementation:* :func:`~generativeaikit.pretraining.systems.objectives.fill_in_the_middle` on
character windows, with character-level split points. At this size the FIM model
learns the format at a small left-to-right cost, but the suffix does not yet beat the
prefix alone; the paper's gains came at hundreds of millions of parameters.

*References:* M. Bavarian et al., "Efficient training of language models to fill in the
middle", arXiv 2207.14255, 2022.

.. minigallery:: ../../examples/pretraining/objectives/plot_12_fill_in_the_middle.py

2023 -- DoReMi: learned domain weights
--------------------------------------

The proportions of web, books, code and other domains in a pretraining mixture were
set by hand. Xie et al. trained a small *reference* model on a default mixture, then a
small *proxy* with Group DRO, which raises the weight of the domains where the proxy
lags the reference most:

.. math::

   \lambda_i = \overline{\max(\ell_\theta - \ell_\text{ref},\ 0)}_{\,i}, \qquad
   \alpha \leftarrow (1 - c)\,\operatorname{normalize}\bigl(\alpha \odot e^{\eta \lambda}\bigr) + \frac{c}{k}.

The average :math:`\alpha` over the run became the mixture for an 8B model, which
reached the baseline's downstream accuracy 2.6 times faster.

*Implementation:* :func:`~generativeaikit.pretraining.systems.doremi.doremi` and
:func:`~generativeaikit.pretraining.systems.doremi.doremi_update` on four domains from
:func:`~generativeaikit.pretraining.utils.data.domain_texts` (Shakespeare, Dyck brackets,
addition and copying), returning a
:class:`~generativeaikit.pretraining.core.base.DoReMiResult`. The main model is the same size as
the proxy.

*References:* S. M. Xie et al., "DoReMi: optimizing data mixtures speeds up language
model pretraining", *NeurIPS*, 2023.

.. minigallery:: ../../examples/pretraining/data/plot_13_doremi.py

2024 -- Multi-token prediction
------------------------------

Gloeckle et al. put :math:`n` output heads on a shared trunk, head :math:`j` predicting
the token :math:`j` steps ahead, and trained on the sum of the losses:

.. math::

   \mathcal{L}_n = -\sum_t \sum_{j=1}^{n} \log p_\theta(x_{t+j} \mid x_{\le t}).

At several billion parameters, four-token prediction improved code models on
generative benchmarks. The extra heads also give a draft for *self-speculative
decoding*, which made inference up to three times faster.

*Implementation:* :func:`~generativeaikit.pretraining.systems.objectives.multi_token_targets` and
:func:`~generativeaikit.pretraining.systems.objectives.multi_token_loss` with ``n_future`` linear
heads, not the paper's extra Transformer layers. At this size the extra heads cost the
first head a little, and self-speculative decoding still accepts more than one token
per pass with output identical to greedy decoding.

*References:* F. Gloeckle, B. Y. Idrissi, B. Rozière, D. Lopez-Paz and G. Synnaeve,
"Better & faster large language models via multi-token prediction", *ICML*, PMLR 235,
2024.

.. minigallery:: ../../examples/pretraining/objectives/plot_14_multi_token_prediction.py

2024 -- Warmup-stable-decay schedules
-------------------------------------

A cosine schedule must know the total number of steps in advance, so every budget
needs its own run. Hu et al. (MiniCPM) held the learning rate constant after warmup
and decayed it only in a short final phase:

.. math::

   \eta_t = \begin{cases} \eta\, t / W & t < W, \\ \eta & W \le t < S, \\
   \eta\, f(t - S) & S \le t \le T, \end{cases}

with :math:`f` decreasing over about the last 10% of steps. Any checkpoint of the
stable phase can be cooled down into a finished model, so one run serves many budgets,
and the run can be continued later.

*Implementation:* :func:`~generativeaikit.pretraining.systems.schedules.wsd` with a linear
cooldown, against the cosine on Shakespeare: a cooldown from each of several stable
checkpoints matches a cosine run of that length.

*References:* S. Hu et al., "MiniCPM: unveiling the potential of small language models
with scalable training strategies", arXiv 2404.06395, 2024.

.. minigallery:: ../../examples/pretraining/schedules/plot_15_wsd.py

2024 -- Muon: orthogonalized momentum
-------------------------------------

Jordan et al. replaced the momentum :math:`M` of each hidden weight matrix by its
nearest semi-orthogonal matrix, so every singular direction of the update moves by the
same amount. The orthogonalization uses five steps of a quintic Newton–Schulz
iteration, only matrix products:

.. math::

   X \leftarrow aX + b\,(XX^\top)X + c\,(XX^\top)^2 X,
   \qquad (a, b, c) = (3.4445,\ -4.7750,\ 2.0315).

Muon set speed records for small GPT training runs (the NanoGPT speedrun). Liu et al.
(2025) added weight decay and matched the update size to AdamW's, and trained a 16B
mixture-of-experts model with about half the compute AdamW needed.

*Implementation:* :func:`~generativeaikit.pretraining.systems.optim.newton_schulz` and
:class:`~generativeaikit.pretraining.systems.optim.Muon` on the hidden matrices from
:func:`~generativeaikit.pretraining.systems.optim.muon_param_groups`, with AdamW for the
embeddings, the head and the vectors.

*References:* K. Jordan et al., "Muon: an optimizer for hidden layers in neural
networks", blog post, 2024, https://kellerjordan.github.io/posts/muon/; J. Liu et al.,
"Muon is scalable for LLM training", arXiv 2502.16982, 2025.

.. minigallery:: ../../examples/pretraining/optim/plot_16_muon.py
