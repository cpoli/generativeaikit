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
adapted many times. This page follows the ideas behind that recipe in three strands that
keep crossing. It starts in 1992 with an averaging trick that large training runs still
use, and then with the layer by layer pretraining of 2006.

The first strand is *what to predict*. In 2006 each layer learned to reconstruct the
layer below. Dai and Le showed that pretraining a recurrent network as a language model
helps a classifier trained afterwards. GPT made the pretrained Transformer the default
starting point. BERT, T5, XLNet, BART, UL2, ELECTRA, fill-in-the-middle and multi-token
prediction then changed the objective while keeping the network. GPT-3 went back to
plain next-token prediction and showed that scale alone lets a model pick up a task from
a few examples in its input.

The second strand is *how to optimize*: cosine restarts, warmup and then layer-wise
step sizes for large batches, mixed precision with loss scaling, ULMFiT's careful
fine-tuning, μP's learning rates that transfer across widths, warmup-stable-decay
schedules and the Muon optimizer. Averaging the weights improves a model after the
steps are done, elastic weight consolidation protects what it knew before, and data,
tensor and pipeline parallelism spread the work over many devices.

The third strand is *what to train on*: repeated text is memorized verbatim, so
deduplicate it; most of a web crawl is not worth reading, so filter it; the mixture of
domains can be learned rather than set by hand; and the text can come from the domain of
the task, or from another model, although a model trained only on generated text
collapses.

Every objective here is a *collator* (a function from a window of text to inputs and
targets) plus a loss, applied to one small Transformer,
:class:`~generativeaikit.pretraining.systems.model.TinyTransformer`, so they can be compared at
equal compute (:doc:`the last example </api/gallery/pretraining/objectives/plot_17_objectives_at_equal_compute>`).
The examples train models of about 30k parameters for a few hundred to two thousand
steps, most of them on the bundled Shakespeare, so they show mechanisms and the shape of
curves, not benchmark scores.

ELMo (Peters et al., 2018) is on the :doc:`tokens page </history/tokens_breakthroughs>`,
because its contribution was word vectors that depend on the sentence.

.. contents:: Timeline
   :local:
   :depth: 1

1992 -- Weight averaging: Polyak–Ruppert, SWA and model soups
-------------------------------------------------------------

With a constant learning rate, stochastic gradient descent ends up wandering around
the minimum. Polyak and Juditsky, and independently Ruppert, showed that the average of
the iterates,

.. math::

   \bar\theta_n = \bar\theta_{n-1} + \frac{\theta_n - \bar\theta_{n-1}}{n},

converges at the best possible asymptotic rate, although no single iterate does.
Stochastic weight averaging (Izmailov et al., 2018) brought the idea to deep networks:
average the weights visited at the end of training with a high learning rate. Model
soups (Wortsman et al., 2022) average copies of one pretrained model that were
fine-tuned with different settings. The *greedy* soup adds a copy only if the held-out
score does not drop. An average costs no more to run than one model, unlike an ensemble.

*Implementation:* :class:`~generativeaikit.pretraining.systems.averaging.WeightAverage`
keeps a uniform or an exponential average;
:func:`~generativeaikit.pretraining.systems.averaging.average_states` and
:func:`~generativeaikit.pretraining.systems.averaging.greedy_soup` mix the soups. The
example checks the :math:`1/n` law on a noisy quadratic, then averages the end of a
training run and six continued copies of a small Transformer. SWA's cyclic learning rate
is not used.

*References:* B. T. Polyak and A. B. Juditsky, "Acceleration of stochastic approximation
by averaging", *SIAM Journal on Control and Optimization* 30, 838–855, 1992,
`DOI <https://doi.org/10.1137/0330046>`__; P. Izmailov, D. Podoprikhin, T. Garipov,
D. Vetrov and A. G. Wilson, "Averaging weights leads to wider optima and better
generalization", *UAI*, 2018, `arXiv:1803.05407 <https://arxiv.org/abs/1803.05407>`__;
M. Wortsman et al., "Model soups: averaging weights of multiple fine-tuned models
improves accuracy without increasing inference time", *ICML*, PMLR 162, 23965–23998,
2022, `arXiv:2203.05482 <https://arxiv.org/abs/2203.05482>`__.

.. minigallery:: ../../examples/pretraining/optim/plot_30_weight_averaging.py

2006 -- Greedy layer-wise pretraining
-------------------------------------

Networks with several sigmoid hidden layers used to fail when trained from random
weights: the gradient shrinks at every layer on its way down, so the lowest layers
hardly move. Hinton, Osindero and Teh trained a deep network one layer at a time without
labels, and only then tuned the whole stack. Bengio et al. showed that the recipe does
not depend on their restricted Boltzmann machines. Each layer can be an autoencoder that
reconstructs the output :math:`h` of the layer below it:

.. math::

   h' &= \sigma(W h + b), \\
   \hat h &= \sigma(W^\mathsf{T} h' + c).

The trained :math:`W` and :math:`b` then start a supervised network. The idea that
unlabelled data can choose the starting point outlived the method. Better initial
weights, rectified units and more labels made the layer by layer training unnecessary.

*Implementation:* :func:`~generativeaikit.pretraining.systems.greedy.greedy_pretrain` on a
:class:`~generativeaikit.pretraining.systems.greedy.DeepSigmoidNet`, with 3000 unlabelled and 300
labelled digits. With five hidden layers the random start stays at chance (11%) and the
pretrained one reaches 72%; with one hidden layer pretraining does not help. The
deep belief net and the deep autoencoder themselves are on the
:doc:`autoencoders page </history/autoencoders_breakthroughs>`.

*References:* G. E. Hinton, S. Osindero and Y.-W. Teh, "A fast learning algorithm for
deep belief nets", *Neural Computation* 18(7), 1527–1554, 2006; Y. Bengio, P. Lamblin,
D. Popovici and H. Larochelle, "Greedy layer-wise training of deep networks", *NIPS* 19,
153–160, 2007.

.. minigallery:: ../../examples/pretraining/transfer/plot_18_greedy_layerwise.py

2015 -- Semi-supervised sequence learning: pretrain, then fine-tune
--------------------------------------------------------------------

Labelled text is scarce and unlabelled text is not. Dai and Le first trained an LSTM
as a language model (or a sequence autoencoder) on unlabelled text, then used its
weights to start a classifier:

.. math::

   \theta_0 &= \arg\min_\theta\; -\sum_t \log p_\theta(x_t \mid x_{<t}), \\
   \theta^\star &= \arg\min_{\theta \text{ from } \theta_0}\; \mathcal{L}_\text{task}(\theta).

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

   \eta_t = \eta_\text{min} &+ \tfrac{1}{2}(\eta_\text{max} - \eta_\text{min}) \\
   &\times \bigl(1 + \cos(\pi\, T_\text{cur} / T_i)\bigr).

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

   g &= \frac{1}{S}\, \nabla_\theta \bigl(S \cdot \mathcal{L}\bigr)_\text{fp16}, \\
   S &\leftarrow \begin{cases} S/2 & \text{if } g \text{ overflowed (skip)}, \\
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

   \eta(B) &= \eta_0 \frac{B}{B_0}, \\
   \eta_t &= \eta(B)\,\min\!\bigl(1, t / t_\text{warm}\bigr).

Warmup is now in almost every Transformer schedule.

*Implementation:* :func:`~generativeaikit.pretraining.systems.schedules.linear_scaling` and
:func:`~generativeaikit.pretraining.systems.schedules.goyal_warmup` with SGD on the Shakespeare
Transformer, where the scaled rate without warmup diverges and the same rate with
warmup trains.

*References:* P. Goyal et al., "Accurate, large minibatch SGD: training ImageNet in 1
hour", arXiv 1706.02677, 2017.

.. minigallery:: ../../examples/pretraining/schedules/plot_04_large_batch_warmup.py

2017 -- LARS and LAMB: a step size for every layer
--------------------------------------------------

Warmup and linear scaling stop working when the batch grows further. You, Gitman and
Ginsburg found one reason: the ratio of the norm of the weights to the norm of their
gradient differs widely between layers, so a learning rate that suits one layer
makes another diverge. LARS makes the step of each layer :math:`l` a fixed fraction
:math:`\kappa` of its weights:

.. math::

   \eta_l = \eta\, \kappa\,
   \frac{\lVert w_l\rVert}{\lVert g_l\rVert + \lambda \lVert w_l\rVert}.

It trained ResNet-50 with batches of 32,000 images. LAMB applies the same idea to
Adam's update :math:`r_l` instead of the gradient,

.. math::

   w_l \leftarrow w_l - \eta\,
   \frac{\lVert w_l\rVert}{\lVert r_l\rVert}\, r_l,

and cut the pretraining of BERT from three days to 76 minutes.

*Implementation:* :class:`~generativeaikit.pretraining.systems.optim.LARS` and
:class:`~generativeaikit.pretraining.systems.optim.LAMB`. In the example the ratio runs from 0.8
to 524 across the tensors of one small Transformer. With the same number of training
windows and a batch 16 times larger, both reach a lower loss than SGD and AdamW, and
none of the four reaches the loss of the small batch.

*References:* Y. You, I. Gitman and B. Ginsburg, "Large batch training of convolutional
networks", arXiv 1708.03888, 2017; Y. You et al., "Large batch optimization for deep
learning: training BERT in 76 minutes", *ICLR*, 2020 (arXiv 1904.00962, 2019).

.. minigallery:: ../../examples/pretraining/optim/plot_19_lars_lamb.py

2017 -- Elastic weight consolidation: continue without forgetting
-----------------------------------------------------------------

A network trained on a second task forgets the first. Kirkpatrick et al. treated the
first task as a prior on the weights. Near its solution :math:`\theta^*` the posterior is
approximated by a Gaussian whose precision is the diagonal of the Fisher information, so
the second task is trained with

.. math::

   L(\theta) &= L_\text{new}(\theta)
   + \frac{\lambda}{2} \sum_i F_i (\theta_i - \theta_i^*)^2, \\
   F_i &= \mathbb{E}\bigl[(\partial_i \log p_\theta)^2\bigr]_{\theta^*}.

Weights that mattered are held stiffly and the others stay free. The problem is the same
when a language model continues its pretraining on a new domain.

*Implementation:* :func:`~generativeaikit.pretraining.systems.forgetting.fisher_diagonal`
and :func:`~generativeaikit.pretraining.systems.forgetting.ewc_penalty`. The Fisher is the
*empirical* one: squared gradients on the data itself, one window at a time, not on
samples from the model. The example moves a character model from Shakespeare to addition
problems and compares EWC with an L2 pull of the same mean stiffness.

*References:* J. Kirkpatrick et al., "Overcoming catastrophic forgetting in neural
networks", *PNAS* 114, 3521–3526, 2017,
`DOI <https://doi.org/10.1073/pnas.1611835114>`__.

.. minigallery:: ../../examples/pretraining/transfer/plot_29_elastic_weight_consolidation.py

2018 -- ULMFiT: discriminative fine-tuning and slanted triangular rates
-----------------------------------------------------------------------

Fine-tuning a pretrained language model with one large learning rate destroys what it
learned (*catastrophic forgetting*). Howard and Ruder gave lower layers smaller rates,
:math:`\eta^{(l-1)} = \eta^{(l)} / 2.6`, and used a schedule that rises quickly and
decays slowly:

.. math::

   \eta_t &= \eta_\text{max} \frac{1 + p\,(r - 1)}{r}, \\
   p &= \begin{cases} t / c & t < c, \\ 1 - \dfrac{t - c}{c\,(1/\kappa - 1)} & t \ge c, \end{cases}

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

   \mathcal{L} &= \mathcal{L}_\text{task} + \lambda\, \mathcal{L}_\text{LM}, \\
   \mathcal{L}_\text{LM} &= -\sum_t \log p_\theta(x_t \mid x_{<t}).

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

   \mathcal{L}_\text{MLM} &= -\sum_{i \in M} \log p_\theta\bigl(x_i \mid \tilde x\bigr), \\
   |M| &\approx 0.15\, T.

*Implementation:* :func:`~generativeaikit.pretraining.systems.objectives.mask_tokens` with the
special tokens of :func:`~generativeaikit.pretraining.systems.model.special_tokens`, on a
non-causal :class:`~generativeaikit.pretraining.systems.model.TinyTransformer`. The example
compares the held-out masked-token loss of a bidirectional and a left-to-right model.
It leaves out next-sentence prediction.

*References:* J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, "BERT: pre-training of
deep bidirectional transformers for language understanding", *NAACL*, 2019 (arXiv
1810.04805, 2018).

.. minigallery:: ../../examples/pretraining/objectives/plot_07_masked_lm.py

2018 -- Data, tensor and pipeline parallelism: GPipe, Megatron-LM and ZeRO
--------------------------------------------------------------------------

Models outgrew the memory of one device, and three ways to split them became standard.
*Data parallelism* copies the model and averages the gradients of the shards. *Pipeline
parallelism* (GPipe, 2018) puts consecutive layers on different devices and cuts the
batch into micro-batches. *Tensor parallelism* (Megatron-LM, 2019) splits the matrices
inside each layer. For an MLP, and for a pipeline of :math:`S` stages and :math:`M`
micro-batches,

.. math::

   \phi(x W_1) W_2 &= \sum_k \phi\bigl(x W_1^{(k)}\bigr) W_2^{(k)}, \\
   \text{busy fraction} &= \frac{M}{M + S - 1}.

Megatron-LM trained 8.3 billion parameters on 512 GPUs. ZeRO (Rajbhandari et al., 2019)
observed that data parallelism stores the same Adam state, gradients and weights on every
device, and split them in three stages. For 7.5 billion parameters on 64 devices this
takes the memory per device from 120 GB to 1.9 GB.

*Implementation:*
:func:`~generativeaikit.pretraining.systems.parallel.data_parallel_gradients`,
:func:`~generativeaikit.pretraining.systems.parallel.tensor_parallel_mlp`,
:func:`~generativeaikit.pretraining.systems.parallel.pipeline_schedule`,
:func:`~generativeaikit.pretraining.systems.parallel.pipeline_utilization` and
:func:`~generativeaikit.pretraining.systems.parallel.zero_memory`. The devices are
simulated in one process: the example checks that the numbers agree and counts memory
and idle time, and measures no speed.

*References:* Y. Huang et al., "GPipe: efficient training of giant neural networks using
pipeline parallelism", *NeurIPS* 32, 2019,
`arXiv:1811.06965 <https://arxiv.org/abs/1811.06965>`__; M. Shoeybi et al., "Megatron-LM:
training multi-billion parameter language models using model parallelism", 2019,
`arXiv:1909.08053 <https://arxiv.org/abs/1909.08053>`__; S. Rajbhandari, J. Rasley,
O. Ruwase and Y. He, "ZeRO: memory optimizations toward training trillion parameter
models", *SC20*, 2020, `arXiv:1910.02054 <https://arxiv.org/abs/1910.02054>`__.

.. minigallery:: ../../examples/pretraining/parallelism/plot_26_parallelism.py

2019 -- T5: span corruption and a systematic study of objectives
----------------------------------------------------------------

Raffel et al. cast every task as text to text and compared pretraining objectives,
architectures and data at a fixed budget. Their choice was *span corruption*: drop
contiguous spans of about 15% of the tokens, replace each by a sentinel, and train the
model to output the sentinels followed by the text they hid,

.. math::

   &\text{the } \langle s_0\rangle \text{ sat on } \langle s_1\rangle \\
   &\quad\longmapsto\; \langle s_0\rangle\ \text{cat}\ \langle s_1\rangle\ \text{the mat}.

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

2019 -- RoBERTa: the training recipe matters as much as the objective
---------------------------------------------------------------------

Several models had beaten BERT with new objectives. Liu et al. kept BERT's masked
language modelling and trained it better: ten times more text, more steps, batches of
thousands of sequences, no next-sentence prediction, and a new mask every time a sequence
is read instead of masks fixed in advance. The result matched or beat the newer
objectives, so a comparison of objectives means little unless both sides are trained
equally well.

With a fixed mask a position is either always a target or never one. With a new mask at
each of :math:`n` readings and a masking rate :math:`p`, the chance that a position has
been a target at least once is

.. math::

   1 - (1 - p)^n.

*Implementation:* :func:`~generativeaikit.pretraining.systems.objectives.mask_tokens`, called once,
ten times or at every reading of the same windows. One fixed mask is memorized (training
loss 0.33, held-out loss 7.59). Ten fixed masks reach 2.69 and a new mask each time 2.58.
In the paper, which has far more text than the model can memorize, the difference between
ten fixed masks and new ones is small.

*References:* Y. Liu et al., "RoBERTa: a robustly optimized BERT pretraining approach",
arXiv 1907.11692, 2019.

.. minigallery:: ../../examples/pretraining/objectives/plot_20_roberta_dynamic_masking.py

2019 -- XLNet: predict the tokens in a random order
---------------------------------------------------

BERT sees both sides of a gap, but predicts its masked tokens independently of each
other. Yang et al. kept a chain-rule factorization and randomized its order :math:`z`:

.. math::

   \max_\theta\; \mathbb{E}_z \Bigl[ \sum_i
   \log p_\theta\bigl(x_{z_i} \mid x_{z_1}, \dots, x_{z_{i-1}}\bigr) \Bigr].

The text keeps its natural order, and only the attention mask follows :math:`z`. Each
position carries two states: a *content* stream that sees its own token and a *query*
stream that knows only the position, from which the token is predicted. XLNet
outperformed BERT on 20 tasks.

*Implementation:*
:func:`~generativeaikit.pretraining.systems.permutation.permutation_masks`,
:class:`~generativeaikit.pretraining.systems.permutation.PermutationLM` and
:func:`~generativeaikit.pretraining.systems.permutation.permutation_loss`, with learned
absolute positions and without the Transformer-XL memory of the original. One trained
model fills a gap of four characters from the left only, from both sides one character at
a time, and from both sides with each character alone, as BERT does.

*References:* Z. Yang, Z. Dai, Y. Yang, J. Carbonell, R. Salakhutdinov and Q. V. Le,
"XLNet: generalized autoregressive pretraining for language understanding", *NeurIPS* 32,
2019, `arXiv:1906.08237 <https://arxiv.org/abs/1906.08237>`__.

.. minigallery:: ../../examples/pretraining/objectives/plot_27_xlnet.py

2019 -- UniLM, BART and UL2: denoisers and mixtures of them
-----------------------------------------------------------

BERT reads in both directions but cannot write, and GPT writes but never sees what comes
next. Three papers trained one model for both. UniLM switched between attention masks,
among them the *prefix LM*, which reads a prefix freely and predicts the rest. BART
corrupted a text and had the model write the whole original. Its best noise, *text
infilling*, replaces spans of random length by a single mask each, so that the model must
also work out how much is missing:

.. math::

   &\text{the } \langle M\rangle \text{ on the mat} \\
   &\quad\longmapsto\; \text{the cat sat on the mat}.

UL2 (2022) showed that which objective wins depends on the task, and trained on a mixture:
short spans (R), a prefix LM (S), and long or many spans (X). A token at the start of the
input names the mode.

*Implementation:* :func:`~generativeaikit.pretraining.systems.objectives.prefix_lm`,
:func:`~generativeaikit.pretraining.systems.objectives.text_infilling` and
:func:`~generativeaikit.pretraining.systems.objectives.mixture_of_denoisers`, on one decoder-only
network. Each model trained on a single objective is best at that objective and poor at
some other. The mixture is never best, and its worst loss (2.99) is lower than the
worst of every other model (3.49 or more).

*References:* L. Dong et al., "Unified language model pre-training for natural language
understanding and generation", *NeurIPS*, 2019; M. Lewis et al., "BART: denoising
sequence-to-sequence pre-training for natural language generation, translation, and
comprehension", *ACL*, 7871–7880, 2020 (arXiv 2019); Y. Tay et al., "UL2: unifying
language learning paradigms", arXiv 2205.05131, 2022.

.. minigallery:: ../../examples/pretraining/objectives/plot_21_denoisers.py

2019 -- Filtering web text: from CCNet and C4 to FineWeb
--------------------------------------------------------

Web crawls supply most of the text for pretraining, and most of a crawl is menus, tables,
spam and broken text. Three kinds of filter followed one another. *Rules*: C4, the corpus
of T5, and later Gopher dropped pages with too few stop words, odd word lengths or
repeated lines. *Perplexity*: CCNet trained an n-gram model on a trusted source such as
Wikipedia and ranked each page by how well the model predicts it,

.. math::

   \operatorname{PP}(x) = \exp\Bigl(-\frac{1}{T} \sum_{t=1}^{T} \log p(x_t \mid x_{<t})\Bigr).

*Classifiers*: FineWeb-Edu and DataComp-LM (both 2024) trained a small classifier on
examples of good pages and kept what it scored highly. At the same training budget, the
filtered text gave clearly better models.

*Implementation:* :func:`~generativeaikit.pretraining.systems.quality.web_documents` mixes
Shakespeare with five kinds of junk, and
:func:`~generativeaikit.pretraining.systems.quality.quality_rules`,
:class:`~generativeaikit.pretraining.systems.quality.NGramPerplexity` and
:class:`~generativeaikit.pretraining.systems.quality.QualityClassifier` are the three filters. The
rules let through all of the spam, which has stop words, and most of the shuffled prose.
The classifier removes the spam. After equal training the held-out loss is 2.76
without a filter, 2.73 with rules, 2.69 with perplexity, 2.65 with the classifier and 2.61
on prose alone.

*References:* G. Wenzek et al., "CCNet: extracting high quality monolingual datasets from
web crawl data", arXiv 1911.00359, 2019; C. Raffel et al., *JMLR* 21(140), 2020, section
2.2; J. W. Rae et al., "Scaling language models: methods, analysis & insights from
training Gopher", arXiv 2112.11446, 2021; G. Penedo et al., "The FineWeb datasets:
decanting the web for the finest text data at scale", arXiv 2406.17557, 2024; J. Li et
al., "DataComp-LM: in search of the next generation of training sets for language
models", arXiv 2406.11794, 2024.

.. minigallery:: ../../examples/pretraining/data/plot_22_web_filtering.py

2020 -- ELECTRA: replaced-token detection
-----------------------------------------

Masked language modelling learns from only 15% of the positions. Clark et al. let a
small masked LM (the generator) fill the masks with plausible tokens, and trained the
main network (the discriminator) to say, at *every* position, whether the token was
replaced:

.. math::

   \mathcal{L} &= \mathcal{L}_\text{MLM}(\theta_G) \\
   &+ \lambda \sum_{t=1}^{T} \operatorname{BCE}\bigl(D_\theta(\tilde x)_t,\ \mathbf{1}[\tilde x_t \ne x_t]\bigr), \\
   \lambda &= 50.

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

2020 -- GPT-3: few-shot learning from scale
-------------------------------------------

Until then a pretrained model was fine-tuned on each new task. Brown et al. trained
GPT-2's design at eight sizes, from 125 million to 175 billion parameters, and changed no
weights afterwards. The task is given in the input, as a few solved examples and a
question:

.. math::

   \hat y = \arg\max_y\; p_\theta(y \mid x_1, y_1, \ldots, x_k, y_k, x).

Accuracy rose with the number of examples :math:`k`, and the gain from the examples rose
with the size of the model. On several tasks the largest model came close to
fine-tuned ones, and prompting became the usual way to use a language model.

*Implementation:* documents from
:func:`~generativeaikit.pretraining.systems.fewshot.few_shot_documents` follow one of 16 hidden
rules, and plain next-token prediction is the only training.
:func:`~generativeaikit.pretraining.systems.fewshot.few_shot_accuracy` after five examples rises
from 32% with 672 parameters to 66% with 26,880, and
:func:`~generativeaikit.pretraining.systems.fewshot.few_shot_ceiling` gives the best possible
reader. The rules are the ones seen in pretraining, so this shows a model recognizing a
task, not learning a new one. How in-context learning works is on the
:doc:`reasoning page </history/reasoning_breakthroughs>`.

*References:* T. B. Brown et al., "Language models are few-shot learners", *NeurIPS*,
2020 (arXiv 2005.14165).

.. minigallery:: ../../examples/pretraining/transfer/plot_23_few_shot.py

2020 -- Domain-adaptive pretraining
-----------------------------------

RoBERTa had read a very broad corpus. Gururangan et al. asked whether that is enough, and
continued its pretraining on unlabelled text from the domain of the task before
fine-tuning. This helped consistently for biomedical papers, computer science and
reviews, and less for news, the domain closest to RoBERTa's own corpus. They estimated
the distance between two domains by the share of common words in their vocabularies:

.. math::

   o(A, B) = \frac{|V_A \cap V_B|}{|V_A \cup V_B|}.

Continued pretraining is still how models for code, medicine or a new language are
usually made from a general one.

*Implementation:* the example continues one Shakespeare model on digit strings, sums or
brackets, then trains a
:func:`~generativeaikit.pretraining.systems.finetune.linear_probe` for a
:func:`~generativeaikit.pretraining.systems.finetune.corruption_task` in each domain. Digit strings
and sums share 73% of their characters, and adapting to either helps on both (by 5 to
12 points). Adapting to brackets, which share 6%, makes the model worse on the other two.

*References:* S. Gururangan et al., "Don't stop pretraining: adapt language models to
domains and tasks", *ACL*, 8342–8360, 2020.

.. minigallery:: ../../examples/pretraining/transfer/plot_24_domain_adaptive.py

2021 -- Duplicated data, verbatim memorization and deduplication
----------------------------------------------------------------

Carlini et al. extracted hundreds of verbatim training sequences from GPT-2 by
prompting it. Lee et al. found long repeated substrings throughout the standard
corpora and removed every repeat of 50 tokens or more (*ExactSubstr*, with a suffix
array). The deduplicated models emitted memorized text about ten times less often and
trained no worse. Kandpal et al. then measured how steeply extraction grows with the
number of copies:

.. math::

   &\text{extraction rate}(c) = \\
   &\quad \Pr\bigl[\operatorname{greedy}(x_{1:k}) = x_{k+1:2k} \\
   &\qquad \big|\; x \text{ appears } c \text{ times}\bigr].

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

   \eta_\text{hidden} &= \eta\, \frac{n_0}{n}, \\
   f(x) &= \frac{n_0}{n}\, W_\text{out}\, h(x), \\
   W_\text{out} &= 0 \text{ at initialization}.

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

   \lambda_i &= \overline{\max(\ell_\theta - \ell_\text{ref},\ 0)}_{\,i}, \\
   \alpha &\leftarrow (1 - c)\,\operatorname{normalize}\bigl(\alpha \odot e^{\eta \lambda}\bigr) + \frac{c}{k}.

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

2023 -- TinyStories and phi-1: synthetic training text
------------------------------------------------------

Small models trained on web text write incoherently. Eldan and Li asked how much of that
is due to the text, and had GPT-3.5 and GPT-4 write millions of short stories with the
vocabulary of a small child. Models below 10 million parameters, trained on these stories
alone, wrote fluent and consistent ones. They also let GPT-4 mark the output for grammar,
creativity and consistency, an early use of a model as judge. Phi-1 did the same for
code: with 1.3 billion parameters and "textbook quality" data, partly filtered and partly
synthetic, it solved 50.6% of HumanEval, more than most models ten times its size.

*Implementation:* :func:`~generativeaikit.pretraining.systems.synthetic.template_stories` writes
stories from a template in place of GPT-4, and
:func:`~generativeaikit.pretraining.systems.synthetic.grade_story` marks spelling, grammar and
consistency by rule. After the same training, 94% of the words that the story model
writes are real, against 22% for the Shakespeare model. Grammar (0.77) is ahead of
consistency (0.36), so the model still loses track of who owns what.

*References:* R. Eldan and Y. Li, "TinyStories: how small can language models be and
still speak coherent English?", arXiv 2305.07759, 2023; S. Gunasekar et al., "Textbooks
are all you need", arXiv 2306.11644, 2023.

.. minigallery:: ../../examples/pretraining/data/plot_25_tinystories.py

2023 -- Model collapse: training on generated text
--------------------------------------------------

What happens when models learn from text that earlier models wrote? Shumailov et al.
trained each generation on the output of the previous one and found that the tails of the
distribution disappear first. A Gaussian fitted by maximum likelihood to :math:`n` samples
of its predecessor already shows it:

.. math::

   \mathbb{E}[\sigma_t^2] = \Bigl(1 - \frac{1}{n}\Bigr)^{t+1} \sigma^2.

Gerstgrasser et al. (2024) showed that this assumes the old data is thrown away. If the
generated text is *added* to the real text, the error stays bounded.

*Implementation:* :func:`~generativeaikit.pretraining.systems.collapse.gaussian_collapse`
and :func:`~generativeaikit.pretraining.systems.collapse.ngram_collapse`, which repeats the
experiment with a bigram model of Shakespeare rather than a neural network, under both
policies.

*References:* I. Shumailov et al., "AI models collapse when trained on recursively
generated data", *Nature* 631, 755–759, 2024,
`DOI <https://doi.org/10.1038/s41586-024-07566-y>`__ (preprint "The curse of recursion",
2023, `arXiv:2305.17493 <https://arxiv.org/abs/2305.17493>`__); M. Gerstgrasser et al.,
"Is model collapse inevitable? Breaking the curse of recursion by accumulating real and
synthetic data", 2024, `arXiv:2404.01413 <https://arxiv.org/abs/2404.01413>`__.

.. minigallery:: ../../examples/pretraining/data/plot_28_model_collapse.py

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

   X &\leftarrow aX + b\,(XX^\top)X + c\,(XX^\top)^2 X, \\
   (a, b, c) &= (3.4445,\ -4.7750,\ 2.0315).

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
