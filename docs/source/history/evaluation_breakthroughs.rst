Evaluation: breakthroughs
=========================

.. include:: /_generated/nav/evaluation.rst

.. epigraph::

   "When a measure becomes a target, it ceases to be a good measure."
   -- Marilyn Strathern's summary of Goodhart's law, 1997

A model is only as good as the number used to judge it. Speech recognition
counted word errors with Levenshtein's edit distance and measured language
models by perplexity. Machine translation and summarisation, which have no
single right answer, settled for n-gram overlap with references (BLEU,
ROUGE) and later for similarity in an embedding space (BERTScore).
Generative image models brought a different question: not "is this sample
right?" but "does this distribution of samples look like the real one?",
answered with classifier features (IS, FID), precision and recall between
distributions (PRD) and divergence frontiers (MAUVE). Calibration asked
whether the model's confidence can be trusted at all.

Large language models broke the reference-based recipe. Benchmarks became
multiple-choice exams scored by likelihood (MMLU), code was scored by
running it (pass@k), and open-ended chat by pairwise preference: from human
votes fitted with the chess ratings of Elo and Bradley–Terry (Chatbot Arena)
or from another LLM acting as a judge. The scale of these models raised two
more problems: their training data may already contain the test set
(contamination), and running every benchmark costs thousands of GPU hours
(tinyBenchmarks).

This chronology traces those ideas through :mod:`generativeaikit.evaluation`. Each
entry gives the method and its key equation, and links the code and a
gallery example that reproduce it. **Several entries need a pretrained
network that this package does not have, so each uses a stand-in that the
entry names.** The image metrics run on Gaussian-mixture feature vectors
passed through a fixed random projection instead of Inception features,
BERTScore uses word embeddings learned from Shakespeare co-occurrences
instead of BERT, the language models are character n-grams fitted to
:func:`generativeaikit.datasets.shakespeare`, and the LLM judge and the Arena voters
are simulated from known skills, so every fit can be checked against the
truth.

.. contents:: Timeline
   :local:
   :depth: 1

1966 -- Levenshtein distance and word error rate
------------------------------------------------

Vladimir Levenshtein defined the distance between two strings as the
fewest insertions, deletions and substitutions that turn one into the
other, in a paper on error-correcting codes. Computed by dynamic
programming, it became the word error rate (WER) of speech recognition and
the character error rate of OCR:

.. math::

   D_{i,j} = \min\big(D_{i-1,j} + 1,\; D_{i,j-1} + 1,\;
   D_{i-1,j-1} + [r_i \ne h_j]\big), \qquad
   \mathrm{WER} = \frac{S + D + I}{N}.

*Implementation:* :func:`generativeaikit.evaluation.systems.edit_distance.levenshtein`
fills the table and backtraces one optimal alignment, and
:func:`~generativeaikit.evaluation.systems.edit_distance.word_error_rate` and
:func:`~generativeaikit.evaluation.systems.edit_distance.character_error_rate` pool
the counts over a corpus. The example aligns a misheard line of *Julius
Caesar* and checks the distance against a breadth-first search over edits.

*References:* V. I. Levenshtein, "Binary codes capable of correcting
deletions, insertions, and reversals", *Soviet Physics Doklady* 10(8),
707–710 (1966).

.. minigallery:: ../../examples/evaluation/text_metrics/plot_01_levenshtein_wer.py

1977 -- Perplexity
------------------

Frederick Jelinek, Robert Mercer, Lalit Bahl and James Baker at IBM needed a
measure of how hard a speech-recognition task was for a language model, one
that did not require running the recogniser. They proposed the perplexity,
the exponentiated cross-entropy on held-out text, read as the effective
number of equally likely choices at each step:

.. math::

   \mathrm{PPL} = \exp\Big(-\frac{1}{T}\sum_{t=1}^T \log P(x_t \mid x_{<t})\Big)
   = 2^{\text{bits per token}}.

*Implementation:* :func:`generativeaikit.evaluation.systems.perplexity.fit_char_ngram`
fits add-one-smoothed character n-grams,
:func:`~generativeaikit.evaluation.systems.perplexity.char_log_probs` scores a text
and :func:`~generativeaikit.evaluation.systems.perplexity.perplexity` and
:func:`~generativeaikit.evaluation.systems.perplexity.bits_per_character` summarise
it. On Shakespeare, training perplexity falls with every order while the
held-out perplexity is lowest at order 5, about 7.1 per character.

*References:* F. Jelinek, R. L. Mercer, L. R. Bahl and J. K. Baker,
"Perplexity—a measure of the difficulty of speech recognition tasks",
*Journal of the Acoustical Society of America* 62(S1), S63 (1977),
`DOI <https://doi.org/10.1121/1.2016299>`__.

.. minigallery:: ../../examples/evaluation/likelihood/plot_02_perplexity.py

1978 -- Elo ratings
-------------------

Arpad Elo's rating system, adopted by FIDE in 1970 and set out in his 1978
book, rates players from game results alone. Each game moves the two
ratings by :math:`K` times the surprise, the result minus its expected
value. Half a century later the first Chatbot Arena leaderboard used it to
rank LLMs:

.. math::

   E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}, \qquad
   R_A \leftarrow R_A + K\,(S_A - E_A).

*Implementation:* :func:`generativeaikit.evaluation.systems.ratings.elo_ratings` runs
the online update over votes from
:func:`~generativeaikit.evaluation.systems.ratings.simulate_votes`, drawn from known
Bradley–Terry skills. The ratings converge to within about 40 points of
the skills converted to Elo units, and reshuffling the same votes moves
them, which is the order dependence that later led Arena to Bradley–Terry.

*References:* A. E. Elo, *The Rating of Chessplayers, Past and Present*,
Arco, New York (1978).

.. minigallery:: ../../examples/evaluation/comparisons/plot_03_elo.py

2002 -- BLEU
------------

Kishore Papineni, Salim Roukos, Todd Ward and Wei-Jing Zhu made machine
translation evaluation cheap: count the candidate's n-grams that appear in
any reference, clipped by the reference counts, take the geometric mean
over :math:`n = 1 \dots 4` and penalise candidates shorter than the
references. It correlated well with human judgements at the corpus level
and became the standard metric for two decades:

.. math::

   \mathrm{BLEU} = \mathrm{BP} \cdot \exp\Big(\tfrac14 \sum_{n=1}^4 \log p_n\Big),
   \qquad \mathrm{BP} = \min\big(1, e^{1 - r/c}\big).

*Implementation:* :func:`generativeaikit.evaluation.systems.overlap.bleu` pools
:func:`~generativeaikit.evaluation.systems.overlap.modified_precision` over the
corpus, with optional add-one smoothing. The example ranks a close
translation, a reworded one and a truncated one of two Shakespeare lines;
the truncated one has perfect precision but loses on brevity.

*References:* K. Papineni, S. Roukos, T. Ward and W.-J. Zhu, "BLEU: a method
for automatic evaluation of machine translation", *Proceedings of ACL*,
311–318 (2002), `ACL Anthology <https://aclanthology.org/P02-1040/>`__.

.. minigallery:: ../../examples/evaluation/text_metrics/plot_04_bleu.py

2004 -- ROUGE
-------------

Chin-Yew Lin turned BLEU around for summarisation, where what matters is
how much of the reference the summary *recalls*. ROUGE-N counts n-gram
recall, and ROUGE-L uses the longest common subsequence, which rewards
words in the right order without requiring them to be adjacent:

.. math::

   R_\mathrm{lcs} = \frac{\mathrm{LCS}(X, Y)}{|X|}, \quad
   P_\mathrm{lcs} = \frac{\mathrm{LCS}(X, Y)}{|Y|}, \quad
   F = \frac{(1 + \beta^2) R P}{R + \beta^2 P}.

*Implementation:* :func:`generativeaikit.evaluation.systems.overlap.rouge_n` and
:func:`~generativeaikit.evaluation.systems.overlap.rouge_l`, with
:func:`~generativeaikit.evaluation.systems.overlap.lcs_length` by dynamic
programming. The example checks the LCS against brute force over
subsequences and shows that shuffling a summary keeps its ROUGE-1 but
lowers its ROUGE-L.

*References:* C.-Y. Lin, "ROUGE: A package for automatic evaluation of
summaries", *Text Summarization Branches Out*, 74–81 (2004),
`ACL Anthology <https://aclanthology.org/W04-1013/>`__.

.. minigallery:: ../../examples/evaluation/text_metrics/plot_05_rouge.py

2016 -- Inception Score
-----------------------

Tim Salimans, Ian Goodfellow and colleagues needed an automatic score for
GAN samples. They ran a pretrained Inception classifier on them: good
samples are classified confidently, and a good generator covers many
classes, so the conditional label distributions should differ from their
average:

.. math::

   \mathrm{IS} = \exp\Big(\mathbb{E}_x\, \mathrm{KL}\big(p(y \mid x) \,\|\, p(y)\big)\Big).

*Implementation:* :func:`generativeaikit.evaluation.systems.generative.inception_score`
with split means and standard deviations. **Stand-in:** samples come from
:func:`~generativeaikit.evaluation.systems.generative.gaussian_mixture_features`
and the "Inception" posterior is the exact Bayes posterior over the mixture
components, from
:func:`~generativeaikit.evaluation.systems.generative.class_posteriors`. The score
falls as modes are dropped and as samples are blurred towards the centre.

*References:* T. Salimans, I. Goodfellow, W. Zaremba, V. Cheung, A. Radford
and X. Chen, "Improved techniques for training GANs", *Advances in Neural
Information Processing Systems* 29 (2016),
`arXiv:1606.03498 <https://arxiv.org/abs/1606.03498>`__.

.. minigallery:: ../../examples/evaluation/generative/plot_06_inception_score.py

2017 -- Calibration and temperature scaling
-------------------------------------------

Chuan Guo, Geoff Pleiss, Yu Sun and Kilian Weinberger found that modern deep
networks, unlike older ones, are overconfident: among predictions made with
90% confidence, far fewer than 90% are right. Reliability diagrams and the
expected calibration error (ECE) measure this, and the simplest fix worked
best, dividing all logits by one temperature fitted on held-out data:

.. math::

   \mathrm{ECE} = \sum_b \frac{|B_b|}{N}\,\big|\mathrm{acc}(B_b) - \mathrm{conf}(B_b)\big|,
   \qquad T^* = \arg\min_T\; -\sum_i \log \mathrm{softmax}(z_i / T)_{y_i}.

*Implementation:* :func:`generativeaikit.evaluation.systems.calibration.reliability_diagram`
bins the predictions, and
:func:`~generativeaikit.evaluation.systems.calibration.fit_temperature` minimises the
NLL over :math:`\log T` with the hand-written gradient
:func:`~generativeaikit.evaluation.systems.calibration.nll_temperature_gradient`.
On :func:`~generativeaikit.evaluation.systems.calibration.synthetic_logits`,
made overconfident by a known factor of 2.5, it recovers :math:`T \approx 2.52`
and cuts the ECE from 0.26 to 0.02.

*References:* C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On
calibration of modern neural networks", *Proceedings of ICML*, PMLR 70,
1321–1330 (2017), `arXiv:1706.04599 <https://arxiv.org/abs/1706.04599>`__.

.. minigallery:: ../../examples/evaluation/likelihood/plot_07_calibration.py

2017 -- Fréchet Inception Distance
----------------------------------

Martin Heusel, Hubert Ramsauer, Thomas Unterthiner, Bernhard Nessler and
Sepp Hochreiter pointed out that the Inception Score never compares samples
with real data. FID fits a Gaussian to the Inception features of each set
and measures the Fréchet (Wasserstein-2) distance between the two:

.. math::

   \mathrm{FID} = \lVert \mu_r - \mu_g \rVert^2
   + \operatorname{tr}\big(\Sigma_r + \Sigma_g - 2 (\Sigma_r \Sigma_g)^{1/2}\big).

*Implementation:* :func:`generativeaikit.evaluation.systems.generative.frechet_distance`
takes the matrix square root through a symmetric eigendecomposition, and
:func:`~generativeaikit.evaluation.systems.generative.fid` applies it to feature
sets. **Stand-in:** the features are Gaussian-mixture points passed through
a fixed random tanh projection,
:func:`~generativeaikit.evaluation.systems.generative.random_projection`, in place
of Inception-v3. FID grows with added noise and with dropped modes, and
matches a direct eigenvalue computation.

*References:* M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler and
S. Hochreiter, "GANs trained by a two time-scale update rule converge to a
local Nash equilibrium", *Advances in Neural Information Processing
Systems* 30 (2017), `arXiv:1706.08500 <https://arxiv.org/abs/1706.08500>`__.

.. minigallery:: ../../examples/evaluation/generative/plot_08_fid.py

2018 -- Precision and recall for distributions
----------------------------------------------

A single number cannot say whether a generator fails by producing bad
samples or by missing parts of the data. Mehdi Sajjadi, Olivier Bachem,
Mario Lucic, Olivier Bousquet and Sylvain Gelly quantised the features of
both sets into clusters and traced a whole curve of attainable
precision–recall pairs between the two histograms:

.. math::

   \alpha(\lambda) = \sum_\omega \min\big(\lambda P(\omega), Q(\omega)\big), \qquad
   \beta(\lambda) = \alpha(\lambda) / \lambda,

summarised by :math:`F_8` (recall) and :math:`F_{1/8}` (precision).

*Implementation:* :func:`generativeaikit.evaluation.systems.divergence.quantize`
clusters the pooled features with k-means,
:func:`~generativeaikit.evaluation.systems.divergence.prd_curve` traces the curve and
:func:`~generativeaikit.evaluation.systems.divergence.prd_scores` averages it over
several clusterings. A generator that drops three of six modes keeps its
precision (:math:`F_{1/8} = 0.98`) but loses recall (:math:`F_8 = 0.50`);
one that invents three modes does the opposite.

*References:* M. S. M. Sajjadi, O. Bachem, M. Lucic, O. Bousquet and
S. Gelly, "Assessing generative models via precision and recall",
*Advances in Neural Information Processing Systems* 31 (2018),
`arXiv:1806.00035 <https://arxiv.org/abs/1806.00035>`__.

.. minigallery:: ../../examples/evaluation/generative/plot_09_prd.py

2019 -- BERTScore
-----------------

Tianyi Zhang, Varsha Kishore, Felix Wu, Kilian Weinberger and Yoav Artzi
replaced exact n-gram matches with soft ones. Each candidate token is
matched greedily to its most similar reference token by cosine similarity
of contextual BERT embeddings, and the reverse gives recall:

.. math::

   R = \frac{1}{|x|}\sum_{x_i \in x} \max_{\hat x_j \in \hat x} \mathbf{x}_i^\top \hat{\mathbf{x}}_j,
   \qquad P = \frac{1}{|\hat x|}\sum_{\hat x_j} \max_{x_i} \mathbf{x}_i^\top \hat{\mathbf{x}}_j.

*Implementation:* :func:`generativeaikit.evaluation.systems.bertscore.bertscore`,
with optional IDF weights from
:func:`~generativeaikit.evaluation.systems.bertscore.idf_weights`. **Stand-in:** the
embeddings come from
:func:`~generativeaikit.evaluation.systems.bertscore.cooccurrence_embeddings`, an
SVD of the positive PMI matrix of Shakespeare word co-occurrences, with
optional mixing of neighbouring tokens for context. "The lord is dead"
scores 0.86 against "the king is dead", and an unrelated line 0.48.

*References:* T. Zhang, V. Kishore, F. Wu, K. Q. Weinberger and Y. Artzi,
"BERTScore: Evaluating text generation with BERT", *International
Conference on Learning Representations* (2020),
`arXiv:1904.09675 <https://arxiv.org/abs/1904.09675>`__.

.. minigallery:: ../../examples/evaluation/text_metrics/plot_10_bertscore.py

2020 -- MMLU and multiple-choice scoring
----------------------------------------

Dan Hendrycks and colleagues collected 57 subjects of exam questions with
four options each to test what a language model knows. A model answers by
scoring each option's likelihood after the question, and the scoring rule
matters: the raw sum favours short options, so variants normalise by length
or by the option's unconditional probability:

.. math::

   \hat a = \arg\max_i \log P(c_i \mid q), \quad
   \frac{\log P(c_i \mid q)}{|c_i|}, \quad
   \log \frac{P(c_i \mid q)}{P(c_i)}.

*Implementation:* :func:`generativeaikit.evaluation.systems.multiple_choice.score_choices`
implements the three rules and
:func:`~generativeaikit.evaluation.systems.multiple_choice.evaluate_multiple_choice`
reports accuracy with its binomial standard error. **Stand-in:** the
questions are Shakespeare cloze items from
:func:`~generativeaikit.evaluation.systems.multiple_choice.cloze_questions`, where
the distractors are other continuations of different lengths, and the model
is a character 5-gram. Accuracy is 0.49 by sum, 0.60 by mean and 0.88 by
PMI.

*References:* D. Hendrycks, C. Burns, S. Basart, A. Zou, M. Mazeika, D. Song
and J. Steinhardt, "Measuring massive multitask language understanding",
*International Conference on Learning Representations* (2021),
`arXiv:2009.03300 <https://arxiv.org/abs/2009.03300>`__.

.. minigallery:: ../../examples/evaluation/likelihood/plot_11_multiple_choice.py

2021 -- pass@k
--------------

Mark Chen and colleagues at OpenAI evaluated Codex by running its programs
against unit tests. With :math:`k` attempts a problem counts as solved if
any one passes. Estimating this by :math:`1 - (1 - c/n)^k` from :math:`n`
samples with :math:`c` correct is biased low, so they gave the unbiased
estimator, the fraction of size-:math:`k` subsets that contain a correct
sample:

.. math::

   \widehat{\text{pass@}k} = 1 - \binom{n - c}{k} \Big/ \binom{n}{k}.

*Implementation:* :func:`generativeaikit.evaluation.systems.pass_at_k.pass_at_k`
uses the numerically stable product form,
:func:`~generativeaikit.evaluation.systems.pass_at_k.pass_at_k_enumerated` counts the
subsets directly, and
:func:`~generativeaikit.evaluation.systems.pass_at_k.simulate_pass_at_k` compares
both estimators with the truth over simulated problems. The example checks
the formula against brute-force enumeration.

*References:* M. Chen et al., "Evaluating large language models trained on
code", arXiv preprint (2021),
`arXiv:2107.03374 <https://arxiv.org/abs/2107.03374>`__.

.. minigallery:: ../../examples/evaluation/comparisons/plot_12_pass_at_k.py

2021 -- MAUVE
-------------

Krishna Pillutla, Swabha Swayamdipta, Rowan Zellers, John Thickstun, Sean
Welleck, Yejin Choi and Zaid Harchaoui compared machine text with human
text through a divergence frontier. Quantise both into clusters, mix the
two histograms, and trace the two KL divergences to the mixture; MAUVE is
the area under the curve:

.. math::

   R_\lambda = \lambda P + (1 - \lambda) Q, \qquad
   \mathcal{C} = \Big\{\big(e^{-c\,\mathrm{KL}(Q \| R_\lambda)},\,
   e^{-c\,\mathrm{KL}(P \| R_\lambda)}\big)\Big\}.

*Implementation:* :func:`generativeaikit.evaluation.systems.divergence.mauve` with
:func:`~generativeaikit.evaluation.systems.divergence.kl_divergence`, on histograms
from :func:`~generativeaikit.evaluation.systems.divergence.quantize`. **Stand-in:**
the "text" is again Gaussian-mixture features through a random projection.
A model that puts more and more of its mass on one mode, a stand-in for
repetitive text, falls from 1.00 to 0.05.

*References:* K. Pillutla, S. Swayamdipta, R. Zellers, J. Thickstun,
S. Welleck, Y. Choi and Z. Harchaoui, "MAUVE: Measuring the gap between
neural text and human text using divergence frontiers", *Advances in
Neural Information Processing Systems* 34 (2021),
`arXiv:2102.01454 <https://arxiv.org/abs/2102.01454>`__.

.. minigallery:: ../../examples/evaluation/generative/plot_13_mauve.py

2023 -- LLM-as-a-judge and position bias
----------------------------------------

Lianmin Zheng and colleagues used GPT-4 to grade chatbot answers on
MT-Bench and found it agreed with human preferences about as often as
humans agree with each other. They also catalogued its biases, chief among
them a preference for the answer shown first. Their remedy is to ask
twice, with the order swapped, and to call an inconsistent pair a tie.

.. math::

   P(\text{first wins}) = \sigma\big(w\,\Delta + b\big), \qquad
   \text{debiased} = \tfrac12\big(\mathbb{1}[A \succ B \mid AB] + \mathbb{1}[A \succ B \mid BA]\big).

*Implementation:* **Stand-in:** the judge is the logistic model above, from
:func:`generativeaikit.evaluation.systems.judge.judge_pairs`, not an LLM.
:func:`~generativeaikit.evaluation.systems.judge.position_consistency`,
:func:`~generativeaikit.evaluation.systems.judge.first_position_rate` and
:func:`~generativeaikit.evaluation.systems.judge.debiased_preference` measure and
remove the bias, and
:func:`~generativeaikit.evaluation.systems.judge.fit_position_bias` recovers
:math:`b` by Newton's method with the hand-written
:func:`~generativeaikit.evaluation.systems.judge.position_bias_gradient`. With
:math:`b = 2` the single-order verdict agrees with the true quality 62% of
the time and the swapped verdict, ties dropped, 87%.

*References:* L. Zheng, W.-L. Chiang, Y. Sheng, S. Zhuang, Z. Wu, Y. Zhuang,
Z. Lin, Z. Li, D. Li, E. P. Xing, H. Zhang, J. E. Gonzalez and I. Stoica,
"Judging LLM-as-a-judge with MT-Bench and Chatbot Arena", *Advances in
Neural Information Processing Systems* 36, Datasets and Benchmarks (2023),
`arXiv:2306.05685 <https://arxiv.org/abs/2306.05685>`__.

.. minigallery:: ../../examples/evaluation/comparisons/plot_14_llm_judge.py

2023 -- Min-K% Prob and contamination
-------------------------------------

Weijia Shi and colleagues asked whether a passage was in a model's
pretraining data, given only the model's token probabilities. The average
loss is a weak signal, because some text is simply easy. Min-K% Prob
instead averages only the :math:`k` per cent least likely tokens: an unseen
passage tends to contain a few very surprising tokens, a memorised one does
not:

.. math::

   \text{Min-}K\%(x) = \frac{1}{|S_k|} \sum_{x_t \in S_k} \log P(x_t \mid x_{<t}),
   \qquad S_k = \text{the } k\% \text{ lowest-probability tokens}.

*Implementation:* :func:`generativeaikit.evaluation.systems.contamination.min_k_prob`
and :func:`~generativeaikit.evaluation.systems.contamination.membership_scores`, with
:func:`~generativeaikit.evaluation.systems.contamination.auroc` by the rank
statistic. **Stand-in:** the "pretrained model" is a character 4-gram fitted
on 80% of 32-character Shakespeare passages, and the other 20% are the
unseen set. Min-K% at :math:`k = 0.1` reaches an AUROC of 0.75, against
0.65 for the average loss.

*References:* W. Shi, A. Ajith, M. Xia, Y. Huang, D. Liu, T. Blevins,
D. Chen and L. Zettlemoyer, "Detecting pretraining data from large
language models", *International Conference on Learning Representations*
(2024), `arXiv:2310.16789 <https://arxiv.org/abs/2310.16789>`__.

.. minigallery:: ../../examples/evaluation/likelihood/plot_15_min_k_prob.py

2024 -- Chatbot Arena and Bradley–Terry
---------------------------------------

Wei-Lin Chiang and colleagues built an open platform where users chat with
two anonymous models side by side and vote for the better answer; by the
paper it had collected over 240,000 votes. They rank the models with the
Bradley–Terry model fitted by maximum likelihood, which, unlike online
Elo, does not depend on the order of the votes, and report bootstrap
confidence intervals:

.. math::

   P(i \succ j) = \sigma(s_i - s_j), \qquad
   \hat s = \arg\max_s \sum_t \log \sigma\big(\pm(s_{a_t} - s_{b_t})\big).

*Implementation:* :func:`generativeaikit.evaluation.systems.ratings.bradley_terry`
uses Hunter's minorise–maximise iteration, checked against the hand-written
:func:`~generativeaikit.evaluation.systems.ratings.bt_gradient`, and
:func:`~generativeaikit.evaluation.systems.ratings.bootstrap_bradley_terry` refits on
resampled votes. **Stand-in:** the votes are simulated from eight known
skills; the fit recovers them to within 0.15.

*References:* W.-L. Chiang, L. Zheng, Y. Sheng, A. N. Angelopoulos, T. Li,
D. Li, B. Zhu, H. Zhang, M. I. Jordan, J. E. Gonzalez and I. Stoica,
"Chatbot Arena: An open platform for evaluating LLMs by human preference",
*Proceedings of ICML*, PMLR 235, 8359–8388 (2024),
`arXiv:2403.04132 <https://arxiv.org/abs/2403.04132>`__.

.. minigallery:: ../../examples/evaluation/comparisons/plot_16_chatbot_arena.py

2024 -- tinyBenchmarks
----------------------

Felipe Maia Polo, Lucas Weber, Leshem Choshen, Yuekai Sun, Gongjun Xu and
Mikhail Yurochkin showed that about 100 curated items are enough to estimate
a model's accuracy on all 14,000 of MMLU. They fit an item response theory
model on the results of many existing models, choose anchor items as
cluster medoids, and predict a new model's full score from its anchor
results:

.. math::

   P(Y_{ij} = 1) = \sigma\big(a_i(\theta_j - b_i)\big), \qquad
   \hat{\mathrm{acc}}_\text{p-IRT} = \frac{1}{N}\Big(\sum_{i \in A} y_i
   + \sum_{i \notin A} \sigma\big(a_i(\hat\theta - b_i)\big)\Big).

*Implementation:* :func:`generativeaikit.evaluation.systems.irt.fit_irt` fits the
2PL model by Adam with the hand-written gradients of
:func:`~generativeaikit.evaluation.systems.irt.irt_loss_and_gradients`,
:func:`~generativeaikit.evaluation.systems.irt.select_anchor_items` picks the
medoids, and :func:`~generativeaikit.evaluation.systems.irt.tiny_benchmark_estimate`
gives the anchor and p-IRT estimates. **Stand-in:** the benchmark is
simulated from the 2PL model, 300 items and 60 models. With 20 items the
p-IRT estimate is off by 0.063 on average, against 0.095 for a random
subset of the same size.

*References:* F. Maia Polo, L. Weber, L. Choshen, Y. Sun, G. Xu and
M. Yurochkin, "tinyBenchmarks: evaluating LLMs with fewer examples", arXiv
preprint (2024), `arXiv:2402.14992 <https://arxiv.org/abs/2402.14992>`__.

.. minigallery:: ../../examples/evaluation/comparisons/plot_17_tiny_benchmarks.py
