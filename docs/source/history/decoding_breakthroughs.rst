Decoding: breakthroughs
=======================

.. include:: /_generated/nav/decoding.rst

.. epigraph::

   "Using likelihood as a decoding objective leads to text that is bland and
   strangely repetitive."
   -- A. Holtzman et al., *The Curious Case of Neural Text Degeneration*, 2019

A language model gives a distribution over the next token, not a text. The
decoder turns those distributions into a sequence, and its choices matter
as much as the model's. Two traditions meet here. *Search* treats decoding
as finding the most probable sequence: exact dynamic programming for hidden
Markov models in 1967, the pruned beam of speech recognition in 1976, and
from 2016 the length penalties and diversity terms that neural translation
needed. Posterior decoding (1974) and minimum Bayes risk (2004) kept the
machinery but changed the goal, from the most probable sequence to the least
expected error. *Sampling* treats it as drawing a sequence that reads like human
text: the Gumbel noise that turns an arg max into a sample, the temperature
inherited from statistical physics, a penalty on repetition, and between 2018
and 2024 a series of truncation rules (top-:math:`k`, nucleus, typical,
min-:math:`p`) that cut the unreliable tail. Since 2018 a third line has
made decoding faster without changing its output, with proposal heads,
draft models, extra heads and the model's own guesses verified in one call. A fourth controls what
comes out: a classifier that steers each token, contrast with a weaker model,
guidance towards the prompt, hidden watermarks and grammars that every output must satisfy.

This chronology traces the ideas behind :mod:`generativeaikit.decoding`, from
Gumbel's extreme values of 1954 to min-:math:`p` sampling of 2024.
Throughout, a model supplies logits :math:`\ell` over a vocabulary
:math:`V` and :math:`p = \operatorname{softmax}(\ell)`; every sampler is a
pure function of the logits and a seeded generator, and every search runs
on a scorer that maps a prefix to next-token log probabilities. The models
are a toy hidden Markov model, random Markov language models whose sequence
distribution can be enumerated exactly, n-gram models, and a 30k-parameter
character TinyGPT trained in seconds on the bundled Shakespeare corpus.
Probability and information theory are taught in mathematicskit, and the
models being decoded are built in :mod:`generativeaikit.ngrams` and
:mod:`generativeaikit.neural`.

.. contents:: Timeline
   :local:
   :depth: 1

1954 -- Gumbel's extreme-value distribution and the Gumbel-max trick
--------------------------------------------------------------------

Emil Gumbel catalogued the limiting laws of maxima of many independent
draws. One of them, the Gumbel distribution, has a property that decoding
relies on: adding independent standard Gumbel noise to unnormalised logits
and taking the arg max draws exactly from their softmax, with no normalising
constant computed. Kool, van Hoof and Welling (2019) showed that keeping the
top :math:`k` perturbed logits samples :math:`k` tokens without
replacement, the basis of stochastic beam search.

.. math::

   P\Big(\arg\max_i (\ell_i + G_i) = j\Big) = \frac{e^{\ell_j}}{\sum_i e^{\ell_i}},
   \qquad G_i = -\log(-\log U_i),\ U_i \sim \mathcal{U}(0, 1).

*Implementation:* :func:`generativeaikit.decoding.systems.sampling.gumbel_max` and
:func:`~generativeaikit.decoding.systems.sampling.gumbel_top_k` perturb a logit vector with a seeded
generator, and :func:`~generativeaikit.decoding.systems.sampling.chi_square_test` compares their
frequencies with the softmax and with the without-replacement law. Gumbel
studied maxima, not sampling; the trick is the later reading used in machine
learning.

*References:* E. J. Gumbel, *Statistical Theory of Extreme Values and Some Practical
Applications*, National Bureau of Standards Applied Mathematics Series 33
(1954); W. Kool, H. van Hoof and M. Welling, "Stochastic beams and where to
find them", ICML (2019), `arXiv:1903.06059 <https://arxiv.org/abs/1903.06059>`__.

.. minigallery:: ../../examples/decoding/sampling/plot_01_gumbel_max.py

1967 -- The Viterbi algorithm
-----------------------------

Andrew Viterbi decoded convolutional codes by dynamic programming. On a
hidden Markov model with :math:`S` states, the same recursion finds the most
probable state path for :math:`T` observations in :math:`O(T S^2)` time
instead of the :math:`O(S^T)` of enumeration. It is exact search, the ideal
that every approximate decoder below falls short of when the state space,
such as all token prefixes, is too large.

.. math::

   \delta_t(j) = \max_i \big[\delta_{t-1}(i) + \log A_{ij}\big] + \log B_j(o_t),
   \qquad \psi_t(j) = \arg\max_i \big[\delta_{t-1}(i) + \log A_{ij}\big].

*Implementation:* :func:`generativeaikit.decoding.systems.search.casino_hmm` builds the occasionally dishonest
casino of Durbin et al. (a fair and a loaded die),
:func:`~generativeaikit.decoding.systems.search.sample_hmm` rolls it, and
:func:`~generativeaikit.decoding.systems.search.viterbi` decodes in log space, checked against brute
force over all :math:`2^{10}` paths with
:func:`~generativeaikit.decoding.systems.search.path_log_prob`. The decoder is the textbook HMM form, not
Viterbi's trellis decoder for codes.

*References:* A. J. Viterbi, "Error bounds for convolutional codes and an asymptotically
optimum decoding algorithm", *IEEE Transactions on Information Theory* 13(2),
260-269 (1967), `DOI <https://doi.org/10.1109/TIT.1967.1054010>`__.

.. minigallery:: ../../examples/decoding/search/plot_06_viterbi.py

1974 -- Forward-backward and posterior decoding
-----------------------------------------------

Viterbi's path is the most probable as a whole, but it need not have the
fewest wrong symbols. Bahl, Cocke, Jelinek and Raviv minimised the symbol
error rate instead, by computing the probability of every state given the
whole received sequence with one pass forwards and one backwards. Speech
recognition used the same recursions to train hidden Markov models (Baum and
Welch had found them for that purpose), and the CTC loss uses them still.

.. math::

   \gamma_t(i) = P(s_t = i \mid o_{1:T})
   = \frac{\alpha_t(i)\, \beta_t(i)}{\sum_j \alpha_t(j)\, \beta_t(j)}, \qquad
   \hat s_t = \arg\max_i \gamma_t(i).

*Implementation:* :func:`generativeaikit.decoding.systems.search.forward_backward` works in log
space and returns an :class:`~generativeaikit.decoding.core.base.HMMPosterior`, checked against the sum
over all :math:`2^{10}` paths. On the dishonest casino it gets more states right than
:func:`~generativeaikit.decoding.systems.search.viterbi`. It decodes hidden Markov models, not the
convolutional codes of the paper, and does not train them.

*References:* L. Bahl, J. Cocke, F. Jelinek and J. Raviv, "Optimal decoding of linear codes
for minimizing symbol error rate", *IEEE Transactions on Information Theory*
20(2), 284-287 (1974), `DOI <https://doi.org/10.1109/TIT.1974.1055186>`__.

.. minigallery:: ../../examples/decoding/search/plot_19_forward_backward.py

1976 -- Beam search in Harpy
----------------------------

Bruce Lowerre's Harpy speech-recognition system at Carnegie Mellon
compiled its grammar and pronunciations into one network, too large for a
full Viterbi search. At each step Harpy kept only the partial hypotheses
scoring close to the best, the *beam*, and discarded the rest. Width one is
greedy decoding, and wider beams approach the exact arg max at a cost linear
in the width. Neural machine translation took over the same search almost
forty years later.

.. math::

   B_t = \operatorname{top}_W \big\{ (y_{<t}, y) : y_{<t} \in B_{t-1},\ y \in V \big\}
   \quad \text{by} \quad \log p(y_{<t}) + \log p(y \mid y_{<t}).

*Implementation:* :func:`generativeaikit.decoding.systems.search.beam_search` keeps a fixed number of
hypotheses (Harpy pruned by a score threshold instead) over any scorer, such as
:func:`~generativeaikit.decoding.systems.search.lm_scorer` for a language model, and stops once
``beam_width`` hypotheses have finished. The example compares it with
:func:`generativeaikit.decoding.systems.models.enumerate_sequences` on random Markov language models from
:func:`~generativeaikit.decoding.systems.models.random_markov_lm`.

*References:* B. T. Lowerre, *The HARPY Speech Recognition System*, PhD thesis,
Carnegie Mellon University (1976).

.. minigallery:: ../../examples/decoding/search/plot_07_beam_search.py

1985 -- Temperature and the Boltzmann machine
---------------------------------------------

Ackley, Hinton and Sejnowski's Boltzmann machine is a network whose units
switch on at random, with the probabilities that statistical physics gives to
a system at temperature :math:`T`. The softmax of a language model is the same
distribution with the logits as negative energies, and the temperature became
the first knob of every text generator: near zero it is greedy, at one it is the
model itself, and far above one it is noise.

.. math::

   p_T(x) = \frac{e^{\ell_x / T}}{\sum_y e^{\ell_y / T}}
   = \arg\max_q \big\{ \mathbb{E}_q[\ell] + T\, H(q) \big\}, \qquad
   \frac{dH}{dT} = \frac{\operatorname{Var}_{p_T}(\ell)}{T^3} .

*Implementation:* ``generate(..., temperature=T)`` divides the logits by :math:`T`,
:func:`generativeaikit.decoding.systems.sampling.entropy` measures the result, and
:func:`~generativeaikit.decoding.systems.sampling.temperature_for_entropy` finds the temperature with
a given entropy by bisection. Only the sampling rule is shown, not the
learning rule of the Boltzmann machine.

*References:* D. H. Ackley, G. E. Hinton and T. J. Sejnowski, "A learning algorithm for
Boltzmann machines", *Cognitive Science* 9(1), 147-169 (1985),
`DOI <https://doi.org/10.1207/s15516709cog0901_7>`__.

.. minigallery:: ../../examples/decoding/sampling/plot_17_temperature.py

2004 -- Minimum Bayes risk decoding
-----------------------------------

Translation is judged by its overlap with a reference, not by its
probability. Kumar and Byrne therefore chose the translation with the best
expected score over what the model might say, a consensus rather than a mode.
Eikema and Aziz (2020) brought the rule to neural translation, using unbiased
samples in place of a beam: the mode of such a model can hold so little
probability that it is a poor summary of it.

.. math::

   \hat y = \arg\max_{h} \sum_y p(y)\, u(h, y)
   \approx \arg\max_{h} \frac1N \sum_{i=1}^N u(h, y_i), \qquad y_i \sim p .

*Implementation:* :func:`generativeaikit.decoding.systems.risk.mbr_decode` takes samples, optional
weights and any utility; :func:`~generativeaikit.decoding.systems.risk.ngram_f1` is the default, a simple
stand-in for BLEU. The example enumerates a small Markov model, so the exact
risk of every sequence is known. With exact match as the utility the rule
returns the most probable sequence.

*References:* S. Kumar and W. Byrne, "Minimum Bayes-risk decoding for statistical machine
translation", HLT-NAACL, 169-176 (2004),
`ACL Anthology <https://aclanthology.org/N04-1022/>`__; B. Eikema and W. Aziz, "Is MAP
decoding all you need? The inadequacy of the mode in neural machine
translation", COLING, 4506-4520 (2020),
`DOI <https://doi.org/10.18653/v1/2020.coling-main.398>`__.

.. minigallery:: ../../examples/decoding/search/plot_18_minimum_bayes_risk.py

2016 -- GNMT length and coverage penalties
------------------------------------------

Every extra token can only lower a sequence's log probability, so beam
search on raw scores prefers short outputs, and in translation it drops
parts of the source. Wu et al.'s Google Neural Machine Translation system
divided the score of each finished hypothesis by a length penalty and added
a coverage penalty that punishes source words the attention never
covered.

.. math::

   s(Y, X) = \frac{\log P(Y \mid X)}{\mathrm{lp}(Y)} + \mathrm{cp}(X; Y), \qquad
   \mathrm{lp}(Y) = \frac{(5 + |Y|)^\alpha}{6^\alpha}, \qquad
   \mathrm{cp}(X; Y) = \beta \sum_i \log \min\Big(\sum_j a_{ij}, 1\Big).

*Implementation:* :func:`generativeaikit.decoding.systems.search.length_penalty`,
:func:`~generativeaikit.decoding.systems.search.coverage_penalty` and :func:`~generativeaikit.decoding.systems.search.gnmt_score`
implement the formulas, and ``beam_search(..., length_penalty=alpha)``
reranks finished hypotheses. With no translation model, the coverage penalty
is only checked on a hand-made attention matrix.

*References:* Y. Wu et al., "Google's neural machine translation system: bridging the
gap between human and machine translation" (2016),
`arXiv:1609.08144 <https://arxiv.org/abs/1609.08144>`__.

.. minigallery:: ../../examples/decoding/search/plot_08_length_penalty.py

2016 -- Diverse beam search
---------------------------

The hypotheses in one beam usually share all but their last few tokens.
Vijayakumar et al. split the beam into :math:`G` groups decoded in turn, and
penalised each group for choosing tokens that earlier groups chose at the
same step. With :math:`\lambda = 0` every group runs the same beam search;
larger :math:`\lambda` trades a little likelihood for different
outputs.

.. math::

   \log p(y \mid y_{<t}) - \lambda \sum_{h < g}
   \#\{\text{group } h \text{ chose } y \text{ at step } t\}.

*Implementation:* :func:`generativeaikit.decoding.systems.search.diverse_beam_search` uses the Hamming
diversity term, and :func:`generativeaikit.decoding.systems.generation.distinct_n` counts distinct
n-grams across the hypotheses of a Shakespeare TinyGPT.

*References:* A. K. Vijayakumar et al., "Diverse beam search: decoding diverse solutions
from neural sequence models", AAAI (2018),
`arXiv:1610.02424 <https://arxiv.org/abs/1610.02424>`__.

.. minigallery:: ../../examples/decoding/search/plot_09_diverse_beam.py

2018 -- Top-k sampling
----------------------

Greedy and beam decoding of open-ended text fall into repetitive loops,
and pure sampling wanders into the long, unreliable tail of the
distribution. For their hierarchical story generator, Fan, Lewis and
Dauphin sampled each word from the :math:`k` most likely ones only,
renormalised.

.. math::

   \tilde p(x) = \frac{p(x)\,[x \in V^{(k)}]}{\sum_{y \in V^{(k)}} p(y)}, \qquad
   V^{(k)} = \text{the } k \text{ most probable tokens}.

*Implementation:* :func:`generativeaikit.decoding.systems.sampling.top_k_filter` masks logits and
:func:`~generativeaikit.decoding.systems.sampling.sample_top_k` samples; the samplers are pure functions
of logits and a generator, tested by chi-square.
:func:`generativeaikit.decoding.systems.generation.generate` drives them on a character-level TinyGPT
rather than a word-level story model.

*References:* A. Fan, M. Lewis and Y. Dauphin, "Hierarchical neural story generation",
ACL (2018), `arXiv:1805.04833 <https://arxiv.org/abs/1805.04833>`__.

.. minigallery:: ../../examples/decoding/sampling/plot_02_top_k.py

2018 -- Blockwise parallel decoding
-----------------------------------

Autoregressive decoding calls the model once per token. Stern, Shazeer and
Uszkoreit added :math:`k` proposal heads that guess the next :math:`k` tokens
at once. A single parallel call of the base model then checks the guesses
and keeps the longest prefix that agrees with its own greedy choices, so the
output is exactly greedy decoding and each call emits between 1 and
:math:`k + 1` tokens.

.. math::

   \hat k = \max\{ j \le k : \hat y_{t+i} = \arg\max_y p(y \mid y_{<t+i})
   \text{ for all } i \le j \}.

*Implementation:* :func:`generativeaikit.decoding.systems.parallel.fit_lookahead` builds the proposals as
a :class:`~generativeaikit.decoding.systems.parallel.LookaheadTable` of n-gram counts (the most frequent
token :math:`j` steps after the context) instead of trained heads, and
:func:`~generativeaikit.decoding.systems.parallel.blockwise_parallel_decode` verifies them.

*References:* M. Stern, N. Shazeer and J. Uszkoreit, "Blockwise parallel decoding for deep
autoregressive models", NeurIPS (2018),
`arXiv:1811.03115 <https://arxiv.org/abs/1811.03115>`__.

.. minigallery:: ../../examples/decoding/fast/plot_11_blockwise_parallel.py

2019 -- Nucleus sampling
------------------------

Holtzman, Buys, Du, Forbes and Choi named the problem *neural text
degeneration* and pointed out that a fixed :math:`k` is wrong both when the
distribution is flat (it cuts plausible tokens) and when it is peaked (it
admits junk). Nucleus or top-:math:`p` sampling keeps the smallest set of
tokens whose total probability reaches :math:`p`, so the set grows when the
model is unsure and shrinks when it is confident.

.. math::

   V^{(p)} = \text{smallest } V' \subseteq V \text{ with } \sum_{x \in V'} p(x) \ge p .

*Implementation:* :func:`generativeaikit.decoding.systems.sampling.top_p_filter` and
:func:`~generativeaikit.decoding.systems.sampling.sample_top_p`, compared on confident and unsure steps of
a Shakespeare TinyGPT.

*References:* A. Holtzman, J. Buys, L. Du, M. Forbes and Y. Choi, "The curious case of
neural text degeneration", ICLR (2020),
`arXiv:1904.09751 <https://arxiv.org/abs/1904.09751>`__.

.. minigallery:: ../../examples/decoding/sampling/plot_03_nucleus.py

2019 -- The repetition penalty
------------------------------

CTRL, a 1.6-billion-parameter model steered by control codes, came with a
small decoding rule that outlived it. Keskar et al. wanted to sample close to
greedily without the loops, so they discounted the score of every token
already generated. A penalty near 1.2 was their compromise between repetition
and sense, and the setting is still offered by most inference libraries.

.. math::

   p(x) = \frac{\exp\big(\ell_x / (T\, \theta_x)\big)}{\sum_y \exp\big(\ell_y / (T\, \theta_y)\big)},
   \qquad \theta_x = \theta \text{ if } x \text{ was generated, else } 1.

*Implementation:* :func:`generativeaikit.decoding.systems.generation.repetition_penalty` and
:func:`~generativeaikit.decoding.systems.generation.repetition_penalty_processor`, which can look back
over a window only. Negative logits are multiplied by :math:`\theta`, as
libraries do, because dividing would raise them. The example also shows a
weakness: the effect depends on the arbitrary zero of the logits.

*References:* N. S. Keskar et al., "CTRL: a conditional transformer language model for
controllable generation" (2019), `arXiv:1909.05858 <https://arxiv.org/abs/1909.05858>`__.

.. minigallery:: ../../examples/decoding/sampling/plot_20_repetition_penalty.py

2019 -- Controlled decoding with a classifier: PPLM, GeDi and FUDGE
-------------------------------------------------------------------

Can a model be steered towards a topic or a tone without retraining it?
Bayes' rule says that only a classifier is missing. PPLM (Dathathri et al.,
December 2019) used its gradient to nudge the hidden states at every step. GeDi
(2020) obtained the classifier from a small class-conditional language model,
which scores all next tokens in one pass per class. FUDGE (2021) trained a
classifier to predict, from unfinished text, whether the finished text will have
the attribute.

.. math::

   P(x_t \mid x_{<t}, a) \propto P(x_t \mid x_{<t})\, P(a \mid x_{\le t})^{\omega} .

*Implementation:* :func:`generativeaikit.decoding.systems.control.attribute_logits` applies the rule
and :func:`~generativeaikit.decoding.systems.control.control_processor` plugs it into generation, with
:func:`~generativeaikit.decoding.systems.control.gedi_discriminator` or
:func:`~generativeaikit.decoding.systems.control.fudge_discriminator` as the classifier. On a mixture of
topics both recover the exact conditional model at :math:`\omega = 1`. PPLM's
gradient steps are described here but not implemented.

*References:* S. Dathathri et al., "Plug and play language models: a simple approach to
controlled text generation", ICLR (2020),
`arXiv:1912.02164 <https://arxiv.org/abs/1912.02164>`__; B. Krause et al., "GeDi: generative
discriminator guided sequence generation", Findings of EMNLP, 4929-4952 (2021),
`arXiv:2009.06367 <https://arxiv.org/abs/2009.06367>`__; K. Yang and D. Klein, "FUDGE:
controlled text generation with future discriminators", NAACL, 3511-3535
(2021), `arXiv:2104.05218 <https://arxiv.org/abs/2104.05218>`__.

.. minigallery:: ../../examples/decoding/control/plot_21_classifier_control.py

2022 -- Locally typical sampling
--------------------------------

Meister, Pimentel, Wiher and Cotterell argued from information theory that
human text keeps each word's surprisal close to the expected surprisal.
Typical sampling ranks tokens by the distance of their surprisal from the
entropy and keeps the closest ones until their mass reaches :math:`\tau`.
Unlike top-:math:`k` and top-:math:`p`, it can drop the *most* likely token
when that token is far more probable than typical.

.. math::

   \big| -\log p(x) - H(p) \big|, \qquad H(p) = -\sum_y p(y) \log p(y).

*Implementation:* :func:`generativeaikit.decoding.systems.sampling.typical_filter` and
:func:`~generativeaikit.decoding.systems.sampling.sample_typical`, on a hand-built distribution and a
Shakespeare TinyGPT.

*References:* C. Meister, T. Pimentel, G. Wiher and R. Cotterell, "Locally typical
sampling", *Transactions of the ACL* 11 (2023),
`arXiv:2202.00666 <https://arxiv.org/abs/2202.00666>`__.

.. minigallery:: ../../examples/decoding/sampling/plot_04_typical.py

2022 -- Contrastive decoding
----------------------------

Li et al. observed that the failures of a large model, such as repetition
and blandness, are even stronger in a small one. Contrastive decoding scores
each token by how much more the *expert* likes it than the *amateur*,
restricted to tokens the expert finds plausible, and searches greedily on
that score. It avoids the loops of greedy decoding without any sampling.

.. math::

   s(x) = \log p_{\text{exp}}(x) - \log p_{\text{ama}}(x), \qquad
   x \in \{x : p_{\text{exp}}(x) \ge \alpha \max_y p_{\text{exp}}(y)\}.

*Implementation:* :func:`generativeaikit.decoding.systems.guidance.contrastive_logits` and
:func:`~generativeaikit.decoding.systems.guidance.contrastive_processor`, with a TinyGPT as the expert and
a character bigram :class:`~generativeaikit.decoding.systems.models.NGramLM` as the amateur, where Li et
al. paired two sizes of the same model family.

*References:* X. L. Li et al., "Contrastive decoding: open-ended text generation as
optimization", ACL (2023),
`arXiv:2210.15097 <https://arxiv.org/abs/2210.15097>`__.

.. minigallery:: ../../examples/decoding/control/plot_13_contrastive.py

2022 -- Speculative sampling
----------------------------

Leviathan, Kalman and Matias, and independently Chen et al. (2023), let a
cheap draft model :math:`q` propose :math:`\gamma` tokens that the target
:math:`p` checks in one parallel call. A draft token :math:`x` is accepted
with probability :math:`\min(1, p(x)/q(x))`, and on the first rejection a
replacement is drawn from the residual, so the output follows :math:`p`
exactly. With a per-token acceptance rate :math:`\alpha`, each target call
yields :math:`(1 - \alpha^{\gamma + 1}) / (1 - \alpha)` tokens on average.

.. math::

   p'(x) = \frac{\max\big(0, p(x) - q(x)\big)}{\sum_y \max\big(0, p(y) - q(y)\big)}, \qquad
   \alpha = \sum_x \min\big(p(x), q(x)\big).

*Implementation:* :func:`generativeaikit.decoding.systems.speculative.speculative_decode` returns a
:class:`~generativeaikit.decoding.core.base.SpeculativeResult` with the acceptance
rate. :func:`~generativeaikit.decoding.systems.speculative.speculative_distribution` computes the exact
output law, which matches :func:`generativeaikit.decoding.systems.models.enumerate_sequences` of the
target. The target call is simulated per token, so the speed-up is counted
in calls, not seconds.

*References:* Y. Leviathan, M. Kalman and Y. Matias, "Fast inference from transformers via
speculative decoding", ICML (2023),
`arXiv:2211.17192 <https://arxiv.org/abs/2211.17192>`__; C. Chen et al.,
"Accelerating large language model decoding with speculative sampling" (2023),
`arXiv:2302.01318 <https://arxiv.org/abs/2302.01318>`__.

.. minigallery:: ../../examples/decoding/fast/plot_10_speculative.py

2022 -- Distortion-free watermarks: from Gumbel to SynthID-Text
---------------------------------------------------------------

In a talk in November 2022, Scott Aaronson described a watermark that leaves the
model's distribution alone. The sampler's random numbers are replaced by ones
computed from a secret key and the preceding tokens, so the text looks random
to everyone except the key holder. Kuditipudi et al. (2023) designed schemes of
this kind that survive edits. Google DeepMind's SynthID-Text (2024) chose the
token by a tournament on keyed bits and was tested on nearly 20 million Gemini
responses.

.. math::

   x^* = \arg\max_x r_x^{1/p(x)}, \qquad P(x^* = x) = p(x), \qquad
   S = -\sum_t \log\big(1 - r_{t, x_t}\big) .

*Implementation:* :func:`generativeaikit.decoding.systems.distortion_free.gumbel_watermark_processor` and
:func:`~generativeaikit.decoding.systems.distortion_free.detect_gumbel_watermark`, then
:func:`~generativeaikit.decoding.systems.distortion_free.tournament_processor` and
:func:`~generativeaikit.decoding.systems.distortion_free.detect_tournament_watermark`. Both detectors
return a :class:`~generativeaikit.decoding.core.base.WatermarkPValue`. The alignment that makes
Kuditipudi et al.'s schemes robust to edits is not implemented, and the keyed
numbers come from a seeded generator, not a cryptographic function.

*References:* S. Aaronson, "My AI safety lecture for UT Effective Altruism", blog post
(28 November 2022), `link <https://scottaaronson.blog/?p=6823>`__; R. Kuditipudi, J.
Thickstun, T. Hashimoto and P. Liang, "Robust distortion-free watermarks for
language models" (2023), `arXiv:2307.15593 <https://arxiv.org/abs/2307.15593>`__;
S. Dathathri et al., "Scalable watermarking for identifying large language model
outputs", *Nature* 634, 818-823 (2024),
`DOI <https://doi.org/10.1038/s41586-024-08025-4>`__.

.. minigallery:: ../../examples/decoding/control/plot_22_distortion_free_watermarks.py

2023 -- A green-list watermark
------------------------------

Kirchenbauer et al. hash the previous token to split the vocabulary into a
green fraction :math:`\gamma` and a red rest, and add :math:`\delta` to every
green logit. Anyone holding the key counts the green tokens and computes a
one-proportion z-score; unwatermarked text is green with probability
:math:`\gamma` per token, so its z-score is roughly standard normal.

.. math::

   z = \frac{|s|_G - \gamma T}{\sqrt{T \gamma (1 - \gamma)}} .

*Implementation:* :func:`generativeaikit.decoding.systems.watermark.green_list`,
:func:`~generativeaikit.decoding.systems.watermark.watermark_processor` and
:func:`~generativeaikit.decoding.systems.watermark.detect_watermark` (with ``unique=True`` scoring each
distinct pair once, as the authors' follow-up recommends), and
:func:`~generativeaikit.decoding.systems.watermark.false_positive_rate` for the normal tail. The example
measures the false positive rate on unwatermarked text and the cost in log
probability. The hash is a seeded generator, not a cryptographic one.

*References:* J. Kirchenbauer et al., "A watermark for large language models", ICML (2023),
`arXiv:2301.10226 <https://arxiv.org/abs/2301.10226>`__.

.. minigallery:: ../../examples/decoding/control/plot_15_watermark.py

2023 -- Classifier-free guidance for language models
----------------------------------------------------

Ho and Salimans steered diffusion models by extrapolating from an
unconditional prediction towards a conditional one. Sanchez et al. applied
the same rule to next-token logits, with the prompt as the condition. Scale
:math:`s = 1` is ordinary decoding and :math:`s > 1` follows the prompt more
closely; a negative prompt replaces the unconditional term and steers away
from it.

.. math::

   \log \tilde p(x \mid c) = \log p(x) + s\,\big(\log p(x \mid c) - \log p(x)\big).

*Implementation:* :func:`generativeaikit.decoding.systems.guidance.cfg_logits` and
:func:`~generativeaikit.decoding.systems.guidance.cfg_processor`, on a
:class:`~generativeaikit.decoding.systems.models.TopicLM` (a mixture of Markov chains selected by a marker
token) whose topic posterior is exact, instead of a pretrained model.

*References:* G. Sanchez et al., "Stay on topic with classifier-free guidance" (2023),
`arXiv:2306.17806 <https://arxiv.org/abs/2306.17806>`__; J. Ho and
T. Salimans, "Classifier-free diffusion guidance" (2022),
`arXiv:2207.12598 <https://arxiv.org/abs/2207.12598>`__.

.. minigallery:: ../../examples/decoding/control/plot_14_cfg.py

2023 -- Grammar-constrained generation
--------------------------------------

Willard and Louf compiled a regular expression into a finite-state machine
and precomputed, for every state, which vocabulary tokens keep the output
inside the language. Masking the other logits then costs one table lookup
per step, and every output parses by construction.

.. math::

   \mathcal{V}(q) = \{ v \in \mathcal{V} : \delta^*(q, v) \text{ is defined and can
   still reach an accepting state} \}.

*Implementation:* :func:`generativeaikit.decoding.systems.grammar.compile_regex` (Thompson's NFA and
the subset construction, written from scratch) returns an
:class:`~generativeaikit.decoding.core.base.FSM`, :func:`~generativeaikit.decoding.systems.grammar.token_index`
builds the :class:`~generativeaikit.decoding.core.base.TokenIndex`, and
:func:`~generativeaikit.decoding.systems.grammar.grammar_processor` masks a TinyGPT trained on the
``generativeaikit.datasets.arithmetic`` problems described by
:func:`~generativeaikit.decoding.systems.grammar.arithmetic_regex`. Tokens are single characters, so no
multi-character token crosses a state boundary.

*References:* B. T. Willard and R. Louf, "Efficient guided generation for large language
models" (2023), `arXiv:2307.09702 <https://arxiv.org/abs/2307.09702>`__.

.. minigallery:: ../../examples/decoding/control/plot_16_grammar.py

2024 -- Medusa heads
--------------------

Cai et al. avoided a separate draft model. They trained :math:`k` small
extra heads on the frozen model's last hidden state, head :math:`j`
predicting the token :math:`j + 1` steps ahead. The top candidates of each
head form a tree of continuations that the base model verifies in one pass
with tree attention, and greedy acceptance keeps the output equal to greedy
decoding.

.. math::

   p_j(y \mid h_t) = \operatorname{softmax}\big(W_{\text{out}}\,
   (h_t + \operatorname{SiLU}(W_j h_t))\big)_y .

*Implementation:* :class:`generativeaikit.decoding.systems.parallel.MedusaHeads`,
:func:`~generativeaikit.decoding.systems.parallel.train_medusa` (Medusa-1, frozen backbone) and
:func:`~generativeaikit.decoding.systems.parallel.medusa_decode`, which verifies each candidate path in
turn rather than with a tree attention mask.

*References:* T. Cai et al., "Medusa: simple LLM inference acceleration framework with
multiple decoding heads", ICML (2024),
`arXiv:2401.10774 <https://arxiv.org/abs/2401.10774>`__.

.. minigallery:: ../../examples/decoding/fast/plot_12_medusa.py

2024 -- EAGLE and lookahead decoding
------------------------------------

Two papers of early 2024 removed the separate draft model in different ways.
EAGLE (Li, Wei, Zhang and Zhang) trains a small head to predict the model's next
hidden state rather than its next token, and feeds it the token just drawn,
without which the next state is ambiguous. Lookahead decoding (Fu, Bailis,
Stoica and Zhang) trains nothing: it guesses several future positions in
parallel by Jacobi iteration and keeps the runs of tokens that appear on the
way, to be verified later. Both leave the output unchanged.

.. math::

   \hat f_{t+1} = h_\theta\big(f_t,\, e(x_{t+1})\big), \qquad
   y_i^{(k+1)} = \arg\max_y\, p\big(y \mid x, y^{(k)}_{<i}\big) .

*Implementation:* :class:`generativeaikit.decoding.systems.lookahead.EagleHead`,
:func:`~generativeaikit.decoding.systems.lookahead.train_eagle` and
:func:`~generativeaikit.decoding.systems.lookahead.eagle_decode` on a Shakespeare TinyGPT, and
:func:`~generativeaikit.decoding.systems.lookahead.lookahead_decode` on any language model. The EAGLE
head is a two-layer network that drafts one greedy chain, where the paper uses a
decoder layer and a tree. Parallel positions are computed one after another, so
the gain is counted in calls, not seconds.

*References:* Y. Li, F. Wei, C. Zhang and H. Zhang, "EAGLE: speculative sampling requires
rethinking feature uncertainty", ICML, PMLR 235, 28935-28948 (2024),
`arXiv:2401.15077 <https://arxiv.org/abs/2401.15077>`__; Y. Fu, P. Bailis, I. Stoica and
H. Zhang, "Break the sequential dependency of LLM inference using lookahead
decoding", ICML, PMLR 235, 14060-14079 (2024),
`arXiv:2402.02057 <https://arxiv.org/abs/2402.02057>`__.

.. minigallery:: ../../examples/decoding/fast/plot_24_eagle.py
   ../../examples/decoding/fast/plot_23_lookahead.py

2024 -- Min-p sampling
----------------------

Nguyen et al. made the truncation threshold proportional to the model's
confidence: a token is kept when its probability is at least a fixed fraction
of the top token's. A confident step keeps few tokens and an unsure one keeps
many, and because the cut scales with the top probability, the kept set
survives the high temperatures at which top-:math:`p` admits the whole
tail.

.. math::

   V^{\min} = \{ x : p(x) \ge p_{\text{base}} \cdot \max_y p(y) \}.

*Implementation:* :func:`generativeaikit.decoding.systems.sampling.min_p_filter` and
:func:`~generativeaikit.decoding.systems.sampling.sample_min_p`, applied after temperature as in the
paper, with samples scored under the untempered TinyGPT instead of by human
raters or benchmarks.

*References:* N. N. Minh, A. Baker, C. Neo, A. Roush, A. Kirsch and R. Shwartz-Ziv,
"Turning up the heat: min-p sampling for creative and coherent LLM outputs",
ICLR (2025), `arXiv:2407.01082 <https://arxiv.org/abs/2407.01082>`__.

.. minigallery:: ../../examples/decoding/sampling/plot_05_min_p.py
