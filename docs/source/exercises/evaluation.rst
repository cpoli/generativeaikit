Exercises: generativeaikit.evaluation
=====================================

.. include:: /_generated/nav/evaluation.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build's doctests, so its code is known to work.

The solutions share this setup:

.. doctest::

   >>> from math import comb
   >>> from collections import Counter
   >>> from generativeaikit.evaluation.utils import softmax, words
   >>> ev = generativeaikit.evaluation
   >>> train = generativeaikit.datasets.shakespeare("train")
   >>> val = generativeaikit.datasets.shakespeare("val")
   >>> alphabet = "".join(sorted(set(train + val)))

1. Text metrics: a word error rate above 1
------------------------------------------

From :doc:`/api/gallery/evaluation/text_metrics/plot_01_levenshtein_wer`.
WER can exceed 1. Construct a reference and hypothesis with WER = 2, and
show that ``word_error_rate`` of two sentences pooled is not the mean of
their individual rates.

.. dropdown:: Solution

   .. doctest::

      >>> r = ev.word_error_rate(["to be"], ["or not to be or not"])
      >>> r.rate, r.errors, r.reference_length
      (2.0, 4, 2)
      >>> b = ev.word_error_rate(["the rest is silence"], ["the rest silence"]).rate
      >>> pooled = ev.word_error_rate(
      ...     ["to be", "the rest is silence"], ["or not to be or not", "the rest silence"]
      ... ).rate
      >>> round((r.rate + b) / 2, 3), round(pooled, 3)
      (1.125, 0.833)

   A two-word reference with four inserted words has four errors over a
   length of two. Insertions are not bounded by the reference length, so
   a hypothesis that babbles can score above 1. Pooling divides the total
   errors, 5, by the total reference length, 6, so long sentences count for
   more; averaging the per-sentence rates lets the short, badly recognised
   one dominate.

2. Likelihood: comparing perplexities across tokenizations
----------------------------------------------------------

From :doc:`/api/gallery/evaluation/likelihood/plot_02_perplexity`. Fit a
word unigram model on the training text and convert its word-level
perplexity to a per-character perplexity that can sit on the plot.

.. dropdown:: Solution

   .. doctest::

      >>> tw, vw = words(train), words(val[:20000])
      >>> counts = Counter(tw)
      >>> N, V = len(tw), len(counts) + 1
      >>> lp = np.log([(counts[w] + 1) / (N + V) for w in vw])
      >>> word_ppl = ev.perplexity(lp)
      >>> chars_per_word = len(val[:20000]) / len(vw)
      >>> round(word_ppl, 1), round(chars_per_word, 2), round(word_ppl ** (1 / chars_per_word), 2)
      (1272.9, 5.45, 3.72)

   The total log-probability of the text is the same however it is counted,
   so the per-character perplexity is the word perplexity to the power
   :math:`1/(\text{characters per word})`. The result, 3.7, looks better than
   any character n-gram on the plot, but it is not a fair comparison: the
   word model predicts lowercase words only and never pays for case,
   punctuation, spaces or newlines, which the character models must
   predict. Comparable perplexities need the same text to be predicted.

3. Comparisons: the Elo K-factor
--------------------------------

From :doc:`/api/gallery/evaluation/comparisons/plot_03_elo`. Rerun with
``k=32`` and ``k=4``. Measure how far the final ratings sit from the targets
and how quickly they get there. What does :math:`K` trade off?

.. dropdown:: Solution

   .. doctest::

      >>> skills = np.array([-1.5, -0.8, -0.2, 0.3, 0.9, 1.4])
      >>> votes = ev.simulate_votes(skills, 6000, seed=0)
      >>> target = 400 * (skills - skills.mean()) / np.log(10) + 1000
      >>> for k in (4, 8, 32):
      ...     err = np.abs(ev.elo_ratings(votes, 6, k=k).history - target).max(1)
      ...     print(k, round(float(err[-1]), 1), int(np.argmax(err < 100)), round(float(err[3000:].mean()), 1))
      4 20.4 710 26.5
      8 38.6 352 38.5
      32 78.7 73 77.2

   The columns are the final worst error, the first game at which every
   rating is within 100 points, and the average worst error over the second
   half. A large :math:`K` reaches the right neighbourhood ten times faster
   but then jitters around it, because every game moves the ratings by up to
   :math:`K`; a small :math:`K` is slow but settles closer. It is the
   step size of a stochastic gradient method, with the same trade-off
   between speed and noise.

4. Text metrics: unsmoothed sentence BLEU
-----------------------------------------

From :doc:`/api/gallery/evaluation/text_metrics/plot_04_bleu`. Compute
sentence-level BLEU without smoothing for the "reworded" system. Why is it
zero, and what does Lin and Och's add-one smoothing change?

.. dropdown:: Solution

   .. doctest::

      >>> refs = [words("the quality of mercy is not strained"),
      ...         words("mercy is not a quality that is strained")]
      >>> cand = words("mercy is a quality not strained")
      >>> plain = ev.bleu([cand], [refs])
      >>> plain.score, [round(float(p), 2) for p in plain.precisions]
      (0.0, [1.0, 0.6, 0.0, 0.0])
      >>> round(ev.bleu([cand], [refs], smooth=True).score, 3)
      0.362

   Every word and three of the five bigrams appear in a reference, but no
   trigram does, so :math:`p_3 = 0` and the geometric mean is zero however
   good the rest is. On a corpus some trigram nearly always matches, but a
   single sentence often has none. Add-one smoothing adds 1 to the matches
   and the totals for :math:`n \ge 2`, so a missing order lowers the score
   instead of zeroing it.

5. Text metrics: ROUGE and paraphrase
-------------------------------------

From :doc:`/api/gallery/evaluation/text_metrics/plot_05_rouge`. Show that
the paraphrase scores below the in-order candidate on every ROUGE variant,
including recall-weighted ROUGE-L with a large ``beta``, even though it is a
fuller summary.

.. dropdown:: Solution

   .. doctest::

      >>> ref = words("brutus and cassius plot to kill caesar before he becomes king")
      >>> cands = {"in order": words("brutus and cassius kill caesar"),
      ...          "paraphrase": words("the conspirators murder caesar to stop him becoming king")}
      >>> for name, c in cands.items():
      ...     print(name, round(ev.rouge_n(c, ref, 1).f, 3), round(ev.rouge_n(c, ref, 2).f, 3),
      ...           round(ev.rouge_l(c, ref).f, 3), round(ev.rouge_l(c, ref, beta=100).f, 3))
      in order 0.625 0.429 0.625 0.455
      paraphrase 0.3 0.0 0.2 0.182

   The paraphrase mentions the motive ("to stop him becoming king"), which
   the in-order candidate leaves out, but "conspirators", "murder" and
   "becoming" match nothing in the reference. ROUGE counts surface forms
   only, so synonyms and inflections earn nothing. Scoring meaning rather
   than strings needs a notion of similar words, which BERTScore takes from
   embeddings.

6. Generative: a degenerate generator with a perfect Inception Score
--------------------------------------------------------------------

From :doc:`/api/gallery/evaluation/generative/plot_06_inception_score`.
Build a generator that outputs only the six mixture means, with no variation
at all, and show that it gets the maximum score.

.. dropdown:: Solution

   .. doctest::

      >>> means = 4.0 * np.eye(6)
      >>> x = np.repeat(means, 500, axis=0)
      >>> round(ev.inception_score(ev.class_posteriors(x, means, 0.6)).mean, 6)
      6.0

   Each output is classified with certainty and the classes are used
   equally, so :math:`H(y) = \log 6` and :math:`H(y \mid x) = 0`: the score
   is the maximum, 6. The generator has memorised six points and has no
   diversity within a class. The Inception Score cannot see this because it
   never compares samples with real data; FID, which compares covariances,
   would penalise it heavily.

7. Likelihood: ECE and the number of bins
-----------------------------------------

From :doc:`/api/gallery/evaluation/likelihood/plot_07_calibration`. Compute
the ECE for ``bins`` from 5 to 100 for the calibrated test set, and explain
why it rises even though the model is calibrated by construction.

.. dropdown:: Solution

   .. doctest::

      >>> test = ev.synthetic_logits(5000, 10, 2.5, seed=1)
      >>> p = softmax(test.logits / 2.5)
      >>> [round(ev.reliability_diagram(p, test.labels, b).ece, 3) for b in (5, 10, 20, 50, 100)]
      [0.016, 0.018, 0.021, 0.032, 0.045]

   Dividing by the true factor 2.5 makes the probabilities exactly the
   ones the labels were drawn from, so the true calibration error is zero.
   The ECE is still positive because each bin's accuracy is a sample mean
   with standard error about :math:`\sqrt{p(1 - p)/|B_b|}`, and the absolute
   value turns that noise into a positive bias. More bins means fewer
   predictions per bin and more noise. The binned ECE is a biased estimator,
   and values from different bin counts or test-set sizes cannot be
   compared.

8. Generative: the small-sample bias of FID
-------------------------------------------

From :doc:`/api/gallery/evaluation/generative/plot_08_fid`. Compute FID
between two independent samples of the *same* distribution for 100, 300,
1000 and 3000 samples. How does the bias scale?

.. dropdown:: Solution

   .. doctest::

      >>> means, net = 2.5 * np.eye(8), ev.random_projection(8, 32, seed=0)
      >>> def feats(n, seed):
      ...     return ev.extract(net, ev.gaussian_mixture_features(n, means, 0.5, seed=seed).x)
      >>> for n in (100, 300, 1000, 3000):
      ...     f = np.mean([ev.fid(feats(n, s), feats(n, s + 100)) for s in range(3)])
      ...     print(n, round(float(f), 3), round(float(n * f)))
      100 0.743 74
      300 0.202 61
      1000 0.065 65
      3000 0.019 58

   The true FID is zero, but the estimate is always positive and
   :math:`n \cdot \mathrm{FID}` stays roughly constant, so the bias falls as
   :math:`1/n`. Sampling noise in the means and covariances only ever adds
   distance. Scores computed from different sample sizes are therefore not
   comparable, which is why FID is reported at a fixed :math:`n` (50,000
   for images) and why Chong and Forsyth proposed extrapolating it to
   :math:`n \to \infty`.

9. Generative: too many clusters for PRD
----------------------------------------

From :doc:`/api/gallery/evaluation/generative/plot_09_prd`. Vary the number
of clusters from 5 to 60 for the "drops 3 modes" model. Why do the curves
become unreliable when there are more clusters than the samples can fill?

.. dropdown:: Solution

   .. doctest::

      >>> means, net = 3.0 * np.eye(6), ev.random_projection(6, 16, seed=0)
      >>> def feats(m, s):
      ...     return ev.extract(net, ev.gaussian_mixture_features(1500, m, 0.4, seed=s).x)
      >>> real, drop, good = feats(means, 1), feats(means[:3], 3), feats(means, 2)
      >>> for k in (5, 20, 60):
      ...     d = ev.prd_scores(real, drop, clusters=k, runs=3, seed=0, n_angles=301)
      ...     g = ev.prd_scores(real, good, clusters=k, runs=3, seed=0, n_angles=301)
      ...     print(k, round(d.f_beta(8), 2), round(d.f_beta(1 / 8), 2), round(g.f_beta(8), 2))
      5 0.67 0.98 ...
      20 0.5 0.97 ...
      60 0.5 0.95 0.98

   With 5 clusters for 6 modes some clusters mix a kept mode with a dropped
   one, so the dropped mass is hidden and recall is overestimated (0.67
   instead of 0.5). From 20 clusters the modes are separated and recall is
   right. But each cluster's frequency is estimated from fewer points, and
   with many clusters the two sets' histograms differ by sampling noise
   alone: precision drifts down and even a perfect generator stops scoring
   1. The number of clusters should be large enough to separate the modes
   and small enough that each cluster holds many samples; Sajjadi et al.
   used 20 and averaged over 10 clusterings.

10. Text metrics: BERTScore with IDF weights
--------------------------------------------

From :doc:`/api/gallery/evaluation/text_metrics/plot_10_bertscore`. Weight
tokens by ``ev.idf_weights`` computed over the lines of the training text.
How does down-weighting "the" and "is" change the F1 of the "lord"
candidate?

.. dropdown:: Solution

   .. doctest::

      >>> emb = ev.cooccurrence_embeddings(train[:300000], 400, 24)
      >>> idf = ev.idf_weights([words(line) for line in train.splitlines() if line.strip()])
      >>> ref, cand = words("the king is dead"), words("the lord is dead")
      >>> round(ev.bertscore(cand, ref, emb).f1, 3), round(ev.bertscore(cand, ref, emb, idf).f1, 3)
      (0.856, 0.831)
      >>> round(idf["the"], 2), round(idf["king"], 2), round(idf["lord"], 2)
      (1.74, 4.44, 4.24)

   Three of the four words match exactly and score 1 whatever the weights.
   IDF gives "the" and "is" small weights and "king" and "lord" large ones,
   so the one imperfect match, lord against king, carries more of the
   score and the F1 drops. This is the intended effect: content words
   decide whether two sentences mean the same thing, and IDF stops a
   sentence from scoring well by matching only function words.

11. Likelihood: multiple choice with equal-length options
---------------------------------------------------------

From :doc:`/api/gallery/evaluation/likelihood/plot_11_multiple_choice`.
Hold the option length fixed (``min_length = max_length = 24``). Which
scoring rules now agree, and why?

.. dropdown:: Solution

   .. doctest::

      >>> model = ev.fit_char_ngram(train, 5, alphabet)
      >>> qs = ev.cloze_questions(val, 300, seed=0, min_length=24, max_length=24)
      >>> res = {m: ev.evaluate_multiple_choice(model, qs, m) for m in ("sum", "mean", "pmi")}
      >>> {m: round(r.accuracy, 2) for m, r in res.items()}
      {'sum': 0.59, 'mean': 0.59, 'pmi': 0.84}
      >>> bool(np.array_equal(res["sum"].predictions, res["mean"].predictions))
      True

   With every option 24 characters long, the mean is the sum divided by the
   same constant, so the two rules make identical choices. PMI still
   differs: it subtracts each option's unconditional log-probability, which
   depends on the option's content, not just its length. It still wins,
   because a continuation that is likely anywhere is not evidence that it
   follows this question.

12. Comparisons: the bias of plug-in pass@k
-------------------------------------------

From :doc:`/api/gallery/evaluation/comparisons/plot_12_pass_at_k`. For one
problem with :math:`p = 0.05` and :math:`k = 10`, compute the expected
plug-in estimate exactly for :math:`n = 10, 20, 50, 200`.

.. dropdown:: Solution

   .. doctest::

      >>> p, k = 0.05, 10
      >>> round(1 - (1 - p) ** k, 4)
      0.4013
      >>> for n in (10, 20, 50, 200):
      ...     e = sum(comb(n, c) * p**c * (1 - p) ** (n - c) * ev.naive_pass_at_k(n, c, k)
      ...             for c in range(n + 1))
      ...     print(n, round(e, 4))
      10 0.2831
      20 0.3365
      50 0.3739
      200 0.3942

   The plug-in :math:`1 - (1 - c/n)^k` is a concave function of the
   estimate :math:`c/n`, so by Jensen's inequality its expectation is below
   the true value. At :math:`n = k = 10` it reports 0.28 for a true 0.40,
   and even 200 samples leave a gap of 0.007. The unbiased estimator has no
   gap at any :math:`n \ge k`.

13. Generative: MAUVE's scaling constant
----------------------------------------

From :doc:`/api/gallery/evaluation/generative/plot_13_mauve`. Recompute the
six scores with ``scaling`` 1, 5 and 20 and check that the order is the
same.

.. dropdown:: Solution

   .. doctest::

      >>> means, net = 3.0 * np.eye(5), ev.random_projection(5, 16, seed=0)
      >>> human = ev.extract(net, ev.gaussian_mixture_features(2000, means, 0.5, seed=1).x)
      >>> def model(r):
      ...     w = np.full(5, (1 - r) / 5)
      ...     w[0] += r
      ...     return ev.extract(net, ev.gaussian_mixture_features(2000, means, 0.5, 2, w).x)
      >>> hists = [ev.quantize(human, model(r), clusters=10, seed=0) for r in (0, 0.2, 0.4, 0.6, 0.8, 1)]
      >>> for c in (1, 5, 20):
      ...     scores = [ev.mauve(h.p, h.q, scaling=c).score for h in hists]
      ...     print(c, bool(np.all(np.diff(scores) < 0)), round(scores[1], 2), round(scores[3], 2))
      1 True 1.0 0.96
      5 True 0.98 0.57
      20 True 0.77 0.02

   The constant :math:`c` only rescales the KL divergences inside
   :math:`e^{-c\,\mathrm{KL}}`, so a model with larger divergences scores
   lower for every :math:`c`. A small :math:`c` squeezes every score
   towards 1 and a large one towards 0; the value only sets the dynamic
   range. MAUVE numbers are comparable only with the same :math:`c`,
   clustering and sample size.

14. Comparisons: verbosity bias survives swapping
-------------------------------------------------

From :doc:`/api/gallery/evaluation/comparisons/plot_14_llm_judge`. Give the
judge a bonus for the longer answer, where length is independent of
quality, and show that swapping the order does *not* remove it.

.. dropdown:: Solution

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> quality = rng.normal(size=(3000, 2))
      >>> longer_a = rng.random(3000) < 0.5
      >>> seen = quality + 1.0 * np.stack([longer_a, ~longer_a], 1)
      >>> s = ev.judge_pairs(seen, 0.0, seed=1)
      >>> pref = ev.debiased_preference(s)
      >>> round(float(pref[longer_a].mean()), 2), round(float(pref[~longer_a].mean()), 2)
      (0.67, 0.33)
      >>> round(float(np.mean(quality[longer_a, 0] > quality[longer_a, 1])), 2)
      0.5

   A is truly better in half of the pairs where it is longer, yet even the
   debiased preference picks it two times in three. Swapping removes a bias
   attached to a *position*, because each answer appears in both positions.
   The length bonus is attached to the *answer* and moves with it, so both
   orders agree on the wrong verdict. Detecting it needs a controlled test,
   such as Zheng et al.'s "repetitive list" attack, where an answer is
   padded with no new content.

15. Likelihood: Min-K% with a higher-order model
------------------------------------------------

From :doc:`/api/gallery/evaluation/likelihood/plot_15_min_k_prob`. Raise
the n-gram order to 6. Why does a model that memorises more make membership
easier to detect?

.. dropdown:: Solution

   .. doctest::

      >>> chunks = [train[i:i + 32] for i in range(0, 32 * 6000, 32)]
      >>> is_seen = np.random.default_rng(0).random(len(chunks)) < 0.8
      >>> seen = [c for c, f in zip(chunks, is_seen) if f][:500]
      >>> unseen = [c for c, f in zip(chunks, is_seen) if not f][:500]
      >>> model_text = "".join(c for c, f in zip(chunks, is_seen) if f)
      >>> for order in (4, 6):
      ...     m = ev.fit_char_ngram(model_text, order, "".join(sorted(set(train))))
      ...     a = [ev.auroc(ev.membership_scores(m, seen, s, 0.1), ev.membership_scores(m, unseen, s, 0.1))
      ...          for s in ("min_k", "loss")]
      ...     print(order, round(a[0], 2), round(a[1], 2))
      4 0.74 0.65
      6 0.96 0.94

   (500 passages per side, half of the example's, to keep the doctest fast.)
   An order-6 model on 150,000 characters has seen most of its contexts
   only once, so it reproduces the training passages almost exactly and
   gives them far higher probability than new text. The gap between seen
   and unseen is the model's overfitting, and membership inference measures
   it. Short passages are the fair test because a 32-character passage
   gives a few dozen tokens of evidence; a 400-character passage averages
   away the noise and is easy for any score, which hides the differences
   between methods.

16. Comparisons: non-uniform Arena sampling
-------------------------------------------

From :doc:`/api/gallery/evaluation/comparisons/plot_16_chatbot_arena`.
Simulate votes where most games are between the top two models, and show
how the intervals change.

.. dropdown:: Solution

   .. doctest::

      >>> skills = np.array([-1.2, -0.7, -0.4, -0.1, 0.1, 0.5, 0.8, 0.9])
      >>> skills = skills - skills.mean()
      >>> uniform = ev.simulate_votes(skills, 4000, seed=0)
      >>> top = ev.simulate_votes(skills[6:], 3000, seed=3)
      >>> rest = ev.simulate_votes(skills, 1000, seed=4)
      >>> skewed = type(uniform)(np.concatenate([top.a + 6, rest.a]),
      ...                        np.concatenate([top.b + 6, rest.b]),
      ...                        np.concatenate([top.a_wins, rest.a_wins]), skills)
      >>> for votes in (uniform, skewed):
      ...     boot = ev.bootstrap_bradley_terry(votes, 8, 100, seed=1)
      ...     gap = np.percentile(boot.samples[:, 7] - boot.samples[:, 6], [2.5, 97.5])
      ...     width = boot.upper - boot.lower
      ...     print(round(float(width[:6].mean()), 2), (np.round(gap, 2) + 0.0).tolist())
      0.23 [-0.3, 0.01]
      0.45 [0.03, 0.16]

   With uniform pairs the six weaker models get intervals of width 0.23 and the
   interval for the gap between the top two includes zero: the leaderboard
   cannot tell them apart. Spending three quarters of the votes on that
   pair shrinks the gap's interval to [0.03, 0.16], which excludes zero, but
   the other six models now have a quarter of the data and their intervals
   double, to 0.45 on average. The scores are centred to mean zero, so the uncertainty of the
   others also leaks into the top two's individual intervals; what the extra
   votes buy is a precise *difference*. Arena samples pairs adaptively for
   exactly this reason.

17. Comparisons: tinyBenchmarks for a stronger model
----------------------------------------------------

From :doc:`/api/gallery/evaluation/comparisons/plot_17_tiny_benchmarks`.
Shift the held-out abilities by +2 (simulate them separately) and compare
the p-IRT and random-subset errors again.

.. dropdown:: Solution

   .. doctest::

      >>> data = ev.simulate_responses(60, 300, seed=0)
      >>> fit = ev.fit_irt(data.responses[:40])
      >>> rng = np.random.default_rng(7)
      >>> theta = rng.standard_normal(20) + 2
      >>> test = rng.random((20, 300)) < ev.irt_probabilities(theta, data.discrimination, data.difficulty)
      >>> truth = test.mean(1)
      >>> anchors, weights = ev.select_anchor_items(data.responses[:40], 20, 0)
      >>> est = [ev.tiny_benchmark_estimate(row[anchors], anchors, weights, fit.discrimination,
      ...                                   fit.difficulty) for row in test]
      >>> rand = np.random.default_rng(0).choice(300, size=len(anchors), replace=False)
      >>> (round(float(np.mean(np.abs([e.p_irt for e in est] - truth))), 3),
      ...  round(float(np.mean(np.abs(test[:, rand].mean(1) - truth))), 3),
      ...  round(float(truth.mean()), 2))
      (0.067, 0.071, 0.79)

   p-IRT is now barely better than a random subset of the same size. The
   anchors were chosen as medoids of how the *old* models answered, which
   separates items around their abilities; for a model two standard
   deviations stronger, most anchors are easy items it always gets right,
   so they carry little information about its ability, and the ability
   estimate is shrunk towards the old models by the prior. Maia Polo et al.
   found the same in practice: the estimators are most reliable for models
   similar to those used to fit the IRT model, and they recommend refitting
   as new models arrive.
