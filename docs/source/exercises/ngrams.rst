Exercises: generativeaikit.ngrams
=================================

.. include:: /_generated/nav/ngrams.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build's doctests, so its code is known to work.

The solutions share this setup, the same one the word-level examples use:

.. doctest::

   >>> from generativeaikit.ngrams.utils import text
   >>> ng = generativeaikit.ngrams
   >>> corpus = generativeaikit.datasets.shakespeare("train")
   >>> words = text.words(corpus)
   >>> vocab = text.build_vocabulary(words, min_count=2)
   >>> train = vocab.encode(words)
   >>> val_words = text.words(generativeaikit.datasets.shakespeare("val"))
   >>> val = vocab.encode(val_words)
   >>> V = len(vocab)
   >>> V, len(train)
   (5903, 198503)

1. Markov chains: a second-order chain
--------------------------------------

From :doc:`/api/gallery/ngrams/information/plot_01_markov_chains`. Fit a
chain on the four states given by the last two vowel/consonant labels. Does
the probability of a vowel after "vowel, vowel" differ from the probability
after "consonant, vowel"?

.. dropdown:: Solution

   .. doctest::

      >>> s = ng.vowel_consonant(corpus[:200_000])  # 1 = vowel
      >>> chain = ng.markov_chain(2 * s[:-1] + s[1:], 4)  # 0 cc, 1 cv, 2 vc, 3 vv
      >>> P = chain.transition
      >>> round(float(P[1, 3]), 3), round(float(P[3, 3]), 3)
      (0.194, 0.056)

   After "consonant, vowel" a second vowel follows 19% of the time, and after
   "vowel, vowel" only 6% of the time. Three vowels in a row are rare, so the
   first-order chain, which gives the same answer for both histories, misses
   real structure. Markov's own count of two-letter histories showed the
   same effect for Russian.

2. Shannon's approximations: whole words
----------------------------------------

From :doc:`/api/gallery/ngrams/information/plot_02_shannon_approximations`.
Generate 20 words from word bigram and trigram models. How much longer do
grammatical runs become?

.. dropdown:: Solution

   .. doctest::

      >>> for order in (2, 3):
      ...     model = ng.kneser_ney(train, V, order)
      ...     print(order, " ".join(vocab.decode(ng.generate(model, 20, seed=1948).tolist())))
      2 <unk> him pass curled you and the duke to pass nym . nathaniel . angelo . costard . but no
      3 <unk> you laugh et <unk> , and you may change publius . maria . pompey . pompey . what shall

   Both models produce locally plausible runs of three or four words ("and
   the duke to pass", "and you may change"), but the trigram's runs are not
   much longer. On 200,000 words most trigram contexts were seen once or
   never, so the model keeps backing off to bigrams. Shannon drew his
   samples from a far larger body of text, a book, by opening it at random.
   The speaker-name lines (``nym .``) are the stage-play format leaking
   through.

3. Zipf's law: Heaps' law
-------------------------

From :doc:`/api/gallery/ngrams/information/plot_03_zipf_law`. Measure the
vocabulary size at ten prefix lengths and fit :math:`\beta` in
:math:`K N^\beta`.

.. dropdown:: Solution

   .. doctest::

      >>> ns = np.geomspace(1000, len(words), 10).astype(int)
      >>> sizes = [len(set(words[:n])) for n in ns]
      >>> sizes
      [351, 540, 822, 1244, 1810, 2460, 3657, 5591, 8423, 11300]
      >>> beta, log_K = np.polyfit(np.log(ns), np.log(sizes), 1)
      >>> round(float(beta), 2)
      0.66

   The vocabulary grows like :math:`N^{0.66}`, never levelling off: every new
   play brings new names and rare words. Count the raw words, not the ids,
   because the ``min_count=2`` vocabulary is capped at its 5903 entries.

4. Shannon's bounds with a weaker predictor
-------------------------------------------

From :doc:`/api/gallery/ngrams/information/plot_04_shannon_entropy`.
Recompute the bounds from a letter bigram model's ranks.

.. dropdown:: Solution

   .. doctest::

      >>> letters = text.encode_letters(text.letters(corpus))
      >>> held = text.encode_letters(text.letters(generativeaikit.datasets.shakespeare("val")))[:20_000]
      >>> for order in (2, 6):
      ...     model = ng.kneser_ney(letters, 27, order)
      ...     b = ng.shannon_bounds(ng.prediction_ranks(model, held), 27)
      ...     print(order, round(b.lower, 2), round(b.upper, 2), round(ng.cross_entropy(model, held), 2))
      2 2.55 3.51 3.36
      6 1.55 2.61 2.21

   Both bounds rise by about a bit, because a weak predictor ranks the true
   letter lower. The bounds are bounds on the entropy only when the predictor
   is as good as possible: the bigram's interval [2.55, 3.51] lies entirely
   above the 6-gram's cross-entropy of 2.21 bits, an achievable rate. This is
   why Shannon used human subjects, the best predictors he had.

5. Good-Turing: the raw estimate breaks down
--------------------------------------------

From :doc:`/api/gallery/ngrams/smoothing/plot_05_good_turing`. Compute the
raw :math:`r^* = (r + 1) N_{r+1} / N_r` for :math:`r = 1, \dots, 30` and find
where it breaks down.

.. dropdown:: Solution

   .. doctest::

      >>> half = np.concatenate([train[i : i + 200] for i in range(0, len(train), 400)])
      >>> N = ng.count_ngrams(half, 2, V).tables[1].counts_of_counts(31)
      >>> r = np.arange(1, 31)
      >>> raw = (r + 1) * N[2:] / N[1:31]
      >>> raw[:8].round(2).tolist()
      [0.32, 1.17, 2.16, 2.96, 4.28, 4.18, 6.63, 7.9]
      >>> int(r[1:][np.diff(raw) < 0][0])
      6

   The adjusted counts first decrease at :math:`r = 6`, and above
   :math:`r \approx 15` they jump up and down (64 at :math:`r = 25`), because
   :math:`N_{r+1}` is a handful of bigrams. Good's paper smoothed the
   :math:`N_r` before using them; ``good_turing`` fits Gale and Sampson's
   log-linear line and switches to it where the raw estimate becomes noisy.

6. Perplexity depends on the vocabulary
---------------------------------------

From :doc:`/api/gallery/ngrams/information/plot_06_perplexity`. Rebuild the
vocabulary with ``min_count=5`` and recompute the trigram perplexity.

.. dropdown:: Solution

   .. doctest::

      >>> v5 = text.build_vocabulary(words, min_count=5)
      >>> t5, val5 = v5.encode(words), v5.encode(val_words)
      >>> len(v5)
      2767
      >>> round(ng.perplexity(ng.kneser_ney(train, V, 3), val), 1)
      161.1
      >>> round(ng.perplexity(ng.kneser_ney(t5, len(v5), 3), val5), 1)
      100.6
      >>> round(float(np.mean(val == 0)), 3), round(float(np.mean(val5 == 0)), 3)
      (0.101, 0.144)

   Perplexity falls from 161 to 101, but the task got easier, not the model
   better: 14% of validation tokens are now ``<unk>`` instead of 10%, and
   ``<unk>`` is one of the most predictable tokens. Models are comparable only
   on the same vocabulary and the same test tokens.

7. Jelinek-Mercer: one weight for every context
-----------------------------------------------

From :doc:`/api/gallery/ngrams/smoothing/plot_07_jelinek_mercer`. Split the
validation contexts by how often they were seen and compute the trigram's
share of the interpolated probability in each bucket.

.. dropdown:: Solution

   .. doctest::

      >>> tr, held = train[:-20_000], train[-20_000:]
      >>> jm = ng.jelinek_mercer(tr, held, V, 3)
      >>> lam = 1 - jm.levels[-1].weights[0]
      >>> rows = ng.windows(val, 3)
      >>> with np.errstate(invalid="ignore"):
      ...     ml = ng.maximum_likelihood(tr, V, 3).prob(rows[:, :2], rows[:, 2])
      >>> share = lam * np.nan_to_num(ml) / jm.prob(rows[:, :2], rows[:, 2])
      >>> seen = ng.lookup(ng.count_ngrams(tr, 2, V).tables[1], ng.encode_ngrams(rows[:, :2], V))
      >>> for lo, hi in [(1, 1), (2, 10), (11, len(tr))]:
      ...     m = (seen >= lo) & (seen <= hi)
      ...     print(lo, int(m.sum()), round(float(share[m].mean()), 3))
      1 1938 0.07
      2 4409 0.129
      11 10083 0.206

   The trigram supplies 7% of the probability after contexts seen once and
   21% after frequent ones. A context seen once gives an unreliable
   distribution, so it should get a smaller weight; a single :math:`\lambda`
   (0.21 here) is tuned mostly on the frequent contexts. Jelinek and Mercer
   tied a separate :math:`\lambda` to each bucket of context counts.

8. Katz against interpolation, seen and unseen
----------------------------------------------

From :doc:`/api/gallery/ngrams/smoothing/plot_08_katz_backoff`. Compare
``katz`` and ``jelinek_mercer`` on validation trigrams seen and unseen in
training.

.. dropdown:: Solution

   .. doctest::

      >>> table = ng.count_ngrams(train, 3, V).tables[2]
      >>> known = ng.lookup(table, ng.encode_ngrams(ng.windows(val, 3), V)) > 0
      >>> for name, model in [("Katz", ng.katz(train, V, 3)), ("JM", jm)]:
      ...     lp = ng.log_probs(model, val)
      ...     print(name, round(float(np.exp(-lp[known].mean())), 1), round(float(np.exp(-lp[~known].mean())), 1))
      Katz 36.0 438.8
      JM 27.8 457.5

   Interpolation wins on seen trigrams (27.8 against 36.0). It adds the
   lower orders, which helps when a trigram was seen only once or twice.
   Katz wins on unseen ones, because it spends all the discounted mass on
   them, scaled to the right total. Most validation trigrams are unseen, so
   the overall winner depends on the mixture; Kneser-Ney combines the
   strengths of both.

9. Church and Hanks: window size
--------------------------------

From :doc:`/api/gallery/ngrams/classes/plot_09_church_hanks`. List the top
pairs involving "king" for windows 2 and 10.

.. dropdown:: Solution

   .. doctest::

      >>> every = text.words(generativeaikit.datasets.shakespeare())
      >>> v_all = text.build_vocabulary(every, min_count=2)
      >>> ids, king = v_all.encode(every), v_all.encode(["king"])[0]
      >>> for window in (2, 10):
      ...     col = ng.association_ratios(ids, len(v_all), window=window, min_count=3)
      ...     pairs = col.pairs[(col.pairs == king).any(axis=1)][:5]
      ...     print(window, [" ".join(v_all.decode(p.tolist())) for p in pairs])
      2 ['the king', 'great king', 'king lear', 'king hath', 'king of']
      10 ["king navarre's", 'king reads', 'dramatis king', 'king navarre', 'king park']

   With a window of 2 the pairs are phrases: "great king", "king lear". With
   10 they are topical: the *Love's Labour's Lost* scenes in the King of
   Navarre's park, and the cast list ("dramatis personae"). Church and Hanks
   made the same contrast between syntactic and semantic association.

10. Suffix arrays: distinct n-grams from the LCP
------------------------------------------------

From :doc:`/api/gallery/ngrams/suffix_arrays/plot_10_suffix_arrays`. Count
the distinct 1- to 4-grams from the LCP array.

.. dropdown:: Solution

   .. doctest::

      >>> index = ng.build_suffix_array(train)
      >>> lcp = ng.lcp_array(index)
      >>> length = len(train) - index.positions
      >>> [int(np.sum((length >= n) & (lcp < n))) for n in range(1, 5)]
      [5903, 67146, 146441, 182719]
      >>> [len(t.keys) for t in ng.count_ngrams(train, 4, V).tables]
      [5903, 67146, 146441, 182719]

   In sorted order, the suffixes that start with the same n-gram are
   adjacent. A suffix starts a new n-gram exactly when it shares fewer than
   :math:`n` tokens with its predecessor and is at least :math:`n` long. One
   array answers the question for every :math:`n`, while ``count_ngrams``
   needs a table per order and runs out of 64-bit codes beyond the 4-gram at
   this vocabulary size.

11. Brown clustering: the top of the tree
-----------------------------------------

From :doc:`/api/gallery/ngrams/classes/plot_11_brown_clusters`. Print the
first merges of the final 50 classes, with their three most frequent words.

.. dropdown:: Solution

   .. doctest::

      >>> brown = ng.brown_clusters(train, V, 50, n_words=1000)
      >>> freq = np.bincount(train, minlength=V)
      >>> def top(c):
      ...     members = np.flatnonzero(brown.clusters == c)
      ...     return vocab.decode(members[np.argsort(-freq[members])][:3].tolist())
      >>> for a, b in brown.merges[:5]:
      ...     print(top(a), top(b))
      ['in', 'by', 'on'] ['with', 'without', 'between']
      ['the', 'your', 'his'] ['my', "gloucester's", "ford's"]
      ['for', 'before', 'after'] ['as', 'till', 'ere']
      ['have', 'had', 'took'] ['am', 'hope']
      ['i'] ['we', 'they']

   The first merges join prepositions, then determiners with possessives,
   then conjunctions, verbs and subject pronouns: the cheapest merges join
   classes that play the same syntactic role. Later merges in the list join
   classes that already absorbed earlier ones, because names are reused.

12. Kneser-Ney: where the gain comes from
-----------------------------------------

From :doc:`/api/gallery/ngrams/smoothing/plot_12_kneser_ney`. Compare
Kneser-Ney with an interpolated model whose lower order is the plain
unigram.

.. dropdown:: Solution

   .. doctest::

      >>> round(ng.perplexity(ng.kneser_ney(train, V, 2, modified=False), val), 1)
      166.7
      >>> round(ng.perplexity(ng.jelinek_mercer(tr, held, V, 2), val), 1)
      184.9

   Interpolated Kneser-Ney's bigram (166.7) beats Jelinek-Mercer's (184.9),
   which mixes in the frequency unigram. Part of the gap comes from absolute
   discounting, which takes more mass from rare bigrams than a single
   :math:`\lambda` does. The rest comes from the continuation counts, which
   send that mass to words that follow many different contexts.

13. Chen and Goodman: the gap against training size
---------------------------------------------------

From :doc:`/api/gallery/ngrams/smoothing/plot_13_chen_goodman`. Compute Katz
minus modified KN, in bits per word, at five training fractions.

.. dropdown:: Solution

   .. doctest::

      >>> cmp = ng.compare_smoothing(
      ...     train, val, V, 3, fractions=(0.1, 0.2, 0.4, 0.7, 1.0), methods=["Katz", "modified Kneser-Ney"]
      ... )
      >>> (np.log2(cmp.perplexity[0]) - np.log2(cmp.perplexity[1])).round(2).tolist()
      [0.23, 0.25, 0.35, 0.27, 0.24]

   Modified KN is a quarter to a third of a bit per word better at every
   size, with no clear trend over a factor of 10 in data. Chen and Goodman
   found the gap fairly constant over several orders of magnitude, and the
   ranking of the methods stable, which is why they could recommend modified
   Kneser-Ney for every data size.

14. Bengio's NPLM without direct connections
--------------------------------------------

From :doc:`/api/gallery/ngrams/classes/plot_14_bengio_nplm`. Train the same
model with ``direct=False``.

.. dropdown:: Solution

   .. doctest::

      >>> v1 = text.build_vocabulary(words, max_size=1000)
      >>> t1, val1 = v1.encode(words), v1.encode(val_words)
      >>> for direct in (True, False):
      ...     model = ng.init_nplm(1000, 3, embedding_dim=16, hidden=32, direct=direct, seed=2003)
      ...     run = ng.train_nplm(t1, model, steps=2000, batch_size=128, lr=2.0, seed=2003)
      ...     print(direct, model.n_params, round(ng.perplexity(run.model, val1), 1))
      True 82056 51.9
      False 50056 53.2

   Without ``W`` the model has 39% fewer parameters and trains to a slightly
   worse perplexity in the same 2000 steps. The direct connections are a
   linear shortcut from the context vectors to the output, learned fast,
   while the tanh path catches up. That matches Bengio et al.'s observation
   that they mostly sped up training.

15. Pitman-Yor: more tables than types
--------------------------------------

From :doc:`/api/gallery/ngrams/smoothing/plot_15_hierarchical_pitman_yor`.
Compare the final number of tables with the number of distinct 1-, 2- and
3-grams.

.. dropdown:: Solution

   .. doctest::

      >>> result = ng.hpylm(train[:60_000], V, 3, sweeps=3, seed=2006)
      >>> result.tables.tolist()
      [86542, 89629, 91376, 92506]
      >>> types = [len(t.keys) for t in ng.count_ngrams(train[:60_000], 3, V).tables]
      >>> types, sum(types)
      ([3990, 26957, 49059], 80006)

   Interpolated Kneser-Ney is the special case with one table per type,
   about 80,000 here. The sampler seats 92,506 customers' tables, at least
   12,500 extra, and the number keeps growing with each sweep. Frequent words
   in frequent contexts spread over several tables, which lowers their
   effective discount, the same correction modified Kneser-Ney's three
   discounts make by hand.

16. Stupid backoff: tuning alpha
--------------------------------

From :doc:`/api/gallery/ngrams/smoothing/plot_16_stupid_backoff`. Sweep
``alpha`` and compute the renormalized perplexity.

.. dropdown:: Solution

   .. doctest::

      >>> for alpha in (0.1, 0.4, 0.9):
      ...     sb = ng.stupid_backoff(train, V, 3, alpha=alpha)
      ...     print(alpha, round(ng.normalized_perplexity(sb, val), 1))
      0.1 549.2
      0.4 259.8
      0.9 210.7

   On Shakespeare the perplexity keeps falling up to ``alpha = 0.9``, far
   from Brants et al.'s 0.4. With 200,000 words most contexts are unseen, so
   backing off is the normal case and a large factor fits better. With
   trillions of words, the setting Brants et al. built it for, the
   higher-order counts are reliable and a stronger penalty on backing off
   pays. They also scored translations with BLEU, not perplexity.

17. Infini-gram: accuracy against match length
----------------------------------------------

From :doc:`/api/gallery/ngrams/suffix_arrays/plot_17_infinigram`. Compute the
argmax accuracy for each effective n.

.. dropdown:: Solution

   .. doctest::

      >>> res = ng.infinigram(index, val, start=1)
      >>> y = val[1:]
      >>> for n in range(2, 11):
      ...     hit = res.effective_n == n
      ...     print(n, int(hit.sum()), round(float(np.mean(res.prediction[hit] == y[hit])), 2))
      2 5134 0.15
      3 9358 0.13
      4 5578 0.11
      5 1404 0.12
      6 241 0.15
      7 47 0.28
      8 19 0.32
      9 8 0.38
      10 3 0.67

   Accuracy is flat, 11-15%, up to 6-token matches, then climbs to 28-67%
   for the few longer ones, the trend Liu et al. found. The counts show why
   the effect is small here: only 79 of 21,794 positions match seven or more
   tokens. On a trillion-token corpus long matches are common, and they
   produce most of the :math:`\infty`-gram's correct predictions.
