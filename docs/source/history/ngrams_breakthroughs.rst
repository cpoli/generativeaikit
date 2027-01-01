N-gram language models: breakthroughs
=====================================

.. include:: /_generated/nav/ngrams.rst

.. epigraph::

   "It must be recognized that the notion 'probability of a sentence' is an
   entirely useless one, under any known interpretation of this term."
   -- Noam Chomsky, 1969

   "Every time I fire a linguist, the performance of the speech recognizer
   goes up."
   -- attributed to Frederick Jelinek, 1980s

A language model gives a probability to every sequence of tokens. Written by
the chain rule as :math:`P(w_1 \dots w_T) = \prod_t P(w_t \mid w_1 \dots
w_{t-1})`, it is a next-token predictor, the same object a transformer
learns today. For most of the twentieth century the predictor was an
*n-gram* model: the history is cut to its last :math:`n - 1` tokens and the
conditional probabilities are estimated from counts. Markov counted vowels
in a poem in 1913. Shannon used letter and word n-grams to measure the
information in English, and speech recognition at IBM, which needed a prior over
sentences, turned them into an engineering discipline built on perplexity and
held-out data.

The central problem was never counting but *smoothing*: most n-grams that a
model will meet were never seen in training, and the maximum-likelihood
estimate gives them probability zero. Laplace's rule of 1774 removes the
zeros but spreads the probability blindly. Forty years of work, from Good and
Turing's estimate of the unseen mass to interpolated and modified
Kneser-Ney, measured by Chen and Goodman's comparison, answered it as well
as counts can. Cache models and maximum-entropy models added evidence from
outside the last few words. The neural language model of 2003 replaced counts with
learned embeddings. The Pitman-Yor process explained Kneser-Ney as Bayesian
inference, and Google's web-scale "stupid backoff" showed that data can beat
cleverness. In 2024, suffix arrays over trillions of tokens brought back the
n-gram with :math:`n` unbounded.

This chronology traces those ideas through :mod:`generativeaikit.ngrams`. Each entry
states the problem, gives the method and its key equation, and links the
code and a gallery example that reproduce it. The word models are trained on
:func:`generativeaikit.datasets.shakespeare`, about 200,000 words, and their
perplexities are measured on its validation split, so the methods can be
compared directly. That corpus is small by the standards of the later
entries, and several examples show where a method's advantage needs more
data than that.

.. contents:: Timeline
   :local:
   :depth: 1

1774 -- Laplace's rule and additive smoothing
---------------------------------------------

An event has happened every time so far. Is it certain to happen again? The
observed frequency says yes, which cannot be right after two or three trials.
Pierre-Simon Laplace took every success rate as equally likely beforehand, and
found that after :math:`s` successes in :math:`n` trials the next one has
probability :math:`(s + 1)/(n + 2)`: as if each outcome had been seen once more
than it was. George Lidstone, an actuary, generalized the rule in 1920 to an
extra count :math:`k` of any size. For a vocabulary of :math:`V` words,

.. math::

   P(w \mid h) = \frac{c(h w) + k}{c(h) + k V}.

No word has probability zero any more. But the unseen words all get the same
share, and with thousands of them that share swallows the counts. In the
example, no value of :math:`k` makes a bigram model better than a unigram
model. Gale and Church explained in 1994 why adding one fails for
language. The smoothing methods below divide the unseen mass by asking a
shorter context.

*Implementation:* :func:`generativeaikit.ngrams.systems.smoothing.additive`
builds the model for any order and :math:`k`. The example checks the rule
against the posterior mean, then sweeps :math:`k`.

*References:* P.-S. Laplace, "Memoir on the probability of the causes of
events" (1774), translated by S. M. Stigler, *Statistical Science* 1(3),
364–378 (1986), `DOI <https://doi.org/10.1214/ss/1177013621>`__.
G. J. Lidstone, "Note on the general case of the Bayes-Laplace formula for
inductive or a posteriori probabilities", *Transactions of the Faculty of
Actuaries* 8, 182–192 (1920). W. A. Gale and K. W. Church, "What is wrong with
adding one?", in *Corpus-Based Research into Language*, 189–198 (1994),
`DOI <https://doi.org/10.1163/9789004653566_015>`__.

.. minigallery:: ../../examples/ngrams/smoothing/plot_18_additive_smoothing.py

1913 -- Markov's chains of letters
----------------------------------

Andrey Markov wanted a real example of dependent trials, to show that the
law of large numbers did not need independence. He took the first 20,000
letters of Pushkin's *Eugene Onegin*, labelled each a vowel or a consonant,
and counted. A vowel followed a vowel far less often than it followed a
consonant, so the letters were not independent, but the frequencies still
settled down. This was the first use of what are now called Markov chains, a
process whose next state depends only on the current one:

.. math::

   P(x_{t+1} = j \mid x_t = i) = P_{ij},
   \qquad \pi = \pi P \;\text{(the stationary distribution).}

*Implementation:* :func:`generativeaikit.ngrams.systems.markov.vowel_consonant`
labels the letters, :func:`~generativeaikit.ngrams.systems.markov.markov_chain`
counts the transitions and
:func:`~generativeaikit.ngrams.systems.markov.stationary_distribution` finds
:math:`\pi`. The example repeats Markov's count on Shakespeare's letters.

*References:* A. A. Markov, "An example of statistical investigation of the
text *Eugene Onegin* concerning the connection of samples in chains",
*Bulletin de l'Académie Impériale des Sciences de St.-Pétersbourg* 7(3),
153–162 (1913); English translation in *Science in Context* 19(4), 591–600
(2006), `DOI <https://doi.org/10.1017/S0269889706001074>`__.

.. minigallery:: ../../examples/ngrams/information/plot_01_markov_chains.py

1948 -- Shannon's approximations to English
-------------------------------------------

To explain what a discrete information source is, Claude Shannon built a
series of artificial ones. The zero-order approximation draws letters
uniformly. The first-order one uses letter frequencies, and the higher
orders draw each letter from its distribution given the previous one or two.
Then he did the same with words. The samples look more and more like English
as the order grows, and the word bigram's sample has runs of four or five
plausible words. In passing, this was the first generative language model,
and its sampling rule is the one used by every model since:

.. math::

   w_t \sim P(\,\cdot \mid w_{t-n+1} \dots w_{t-1}) = \frac{c(w_{t-n+1} \dots w_{t-1}\, \cdot\,)}{c(w_{t-n+1} \dots w_{t-1})}.

*Implementation:* :func:`generativeaikit.ngrams.systems.markov.generate` samples
from any :class:`~generativeaikit.ngrams.core.base.LanguageModel`, here smoothed letter
and word models from :func:`~generativeaikit.ngrams.systems.smoothing.kneser_ney`, so
an unseen context backs off instead of stopping. Shannon drew his samples by
hand from a book; the example draws them from Shakespeare's statistics.

*References:* C. E. Shannon, "A mathematical theory of communication",
*Bell System Technical Journal* 27(3), 379–423 (1948),
`DOI <https://doi.org/10.1002/j.1538-7305.1948.tb01338.x>`__.

.. minigallery:: ../../examples/ngrams/information/plot_02_shannon_approximations.py

1949 -- Zipf's law
------------------

George Kingsley Zipf ranked the words of a text by frequency and found that
the frequency is roughly inversely proportional to the rank: the second most
common word occurs about half as often as the first, the tenth a tenth as
often. He explained it by a "principle of least effort" between speaker and
listener; the explanation has not lasted, but the law has, across languages
and corpora. For language models it means the vocabulary has a long tail
that never runs out. Half the word types occur once, and every new text
brings words never seen before, the reason smoothing is needed at all:

.. math::

   f_r \approx \frac{C}{r^{s}}, \quad s \approx 1,
   \qquad \log f_r = \log C - s \log r.

*Implementation:* :func:`generativeaikit.ngrams.systems.zipf.rank_frequency` sorts
the counts and :func:`~generativeaikit.ngrams.systems.zipf.zipf_fit` fits the line on
log-log axes over a chosen range of ranks. The exercise measures the
companion Heaps' law, the growth of the vocabulary with the text length.

*References:* G. K. Zipf, *Human Behavior and the Principle of Least
Effort*, Addison-Wesley (1949).

.. minigallery:: ../../examples/ngrams/information/plot_03_zipf_law.py

1951 -- Shannon's entropy of English
------------------------------------

How many bits does each letter of English really carry? Shannon computed the
n-gram entropies :math:`F_N` from letter statistics, which fall as the
context grows: 4.14 bits for single letters, 3.56 for pairs and 3.3 for
triples. Counts of longer contexts were out of reach, so he turned to people.
A subject guessed each next letter of a passage until right, and the
frequencies :math:`q_i` with which the *i*-th guess was correct give both a
lower and an upper bound on the entropy. His estimate was about one bit per
letter for long contexts, and it stood as the target for language models for
decades:

.. math::

   \sum_{i} i\,(q_i - q_{i+1}) \log_2 i \;\le\; H \;\le\; -\sum_i q_i \log_2 q_i.

*Implementation:* :func:`generativeaikit.ngrams.systems.entropy.ngram_entropies`
computes :math:`F_N`. A smoothed letter model plays Shannon's subject:
:func:`~generativeaikit.ngrams.systems.entropy.prediction_ranks` records the rank of
the true letter in the model's guesses and
:func:`~generativeaikit.ngrams.systems.entropy.shannon_bounds` turns the ranks into
the two bounds. A model is a weaker guesser than a person, so the bounds sit
above Shannon's.

*References:* C. E. Shannon, "Prediction and entropy of printed English",
*Bell System Technical Journal* 30(1), 50–64 (1951),
`DOI <https://doi.org/10.1002/j.1538-7305.1951.tb01366.x>`__.

.. minigallery:: ../../examples/ngrams/information/plot_04_shannon_entropy.py

1953 -- The Good-Turing estimate
--------------------------------

At Bletchley Park, Alan Turing needed the probability that the next German
naval code group would be one not yet seen. His answer, worked out and
published after the war by his assistant I. J. Good, is that the total
probability of all unseen species is the fraction of observations that were
species seen exactly once. More generally, an item seen :math:`r` times
should be treated as if seen :math:`r^*` times. The raw :math:`N_r`, the
number of items seen :math:`r` times, are noisy for large :math:`r`, so Good
smoothed them first; Gale and Sampson's "simple Good-Turing" of 1995 fits a
line to :math:`\log N_r`:

.. math::

   P_0 = \frac{N_1}{N}, \qquad r^* = (r + 1)\,\frac{N_{r+1}}{N_r}.

*Implementation:* :func:`generativeaikit.ngrams.systems.smoothing.good_turing`
computes Gale and Sampson's estimate and
:func:`~generativeaikit.ngrams.systems.smoothing.good_turing_model` turns it into a
bigram model that backs off to the unigram for the unseen mass.

*References:* I. J. Good, "The population frequencies of species and the
estimation of population parameters", *Biometrika* 40(3–4), 237–264 (1953),
`DOI <https://doi.org/10.1093/biomet/40.3-4.237>`__; W. A. Gale and G.
Sampson, "Good-Turing frequency estimation without tears", *Journal of
Quantitative Linguistics* 2(3), 217–237 (1995),
`DOI <https://doi.org/10.1080/09296179508590051>`__.

.. minigallery:: ../../examples/ngrams/smoothing/plot_05_good_turing.py

1976 -- The noisy channel and speech recognition
------------------------------------------------

Early speech recognizers were built from hand-written rules of phonetics and
grammar. Frederick Jelinek's group at IBM treated the problem as one of
Shannon's: a speaker's words :math:`w` pass through a noisy channel and arrive
as a signal :math:`x`. By Bayes' rule the best guess is

.. math::

   \hat w = \arg\max_w P(w)\, P(x \mid w),

where the channel :math:`P(x \mid w)` is an acoustic model and the prior
:math:`P(w)` is a language model. Both are estimated from data, separately, and
the search for the best sentence combines them. This is why n-gram models were
built at all, and the same equation later drove spelling correction and
statistical machine translation.

*Implementation:* :func:`generativeaikit.ngrams.systems.noisy_channel.noisy_channel_decode`
finds the best sentence with the Viterbi algorithm. The channel here is a bad
typist instead of a microphone, as in Kernighan, Church and Gale's spelling
corrector: :func:`~generativeaikit.ngrams.systems.noisy_channel.garble` replaces
letters at random and :func:`~generativeaikit.ngrams.systems.noisy_channel.spelling_candidates`
scores the words that may have been meant. The example measures how much the
language model adds to the channel alone.

*References:* F. Jelinek, "Continuous speech recognition by statistical
methods", *Proceedings of the IEEE* 64(4), 532–556 (1976),
`DOI <https://doi.org/10.1109/PROC.1976.10159>`__. L. R. Bahl,
F. Jelinek and R. L. Mercer, "A maximum likelihood approach to continuous speech
recognition", *IEEE Transactions on Pattern Analysis and Machine Intelligence*
5(2), 179–190 (1983), `DOI <https://doi.org/10.1109/TPAMI.1983.4767370>`__.
M. D. Kernighan, K. W. Church and W. A. Gale, "A spelling correction program
based on a noisy channel model", *COLING 1990*, vol. 2, 205–210 (1990),
`ACL Anthology <https://aclanthology.org/C90-2036/>`__.

.. minigallery:: ../../examples/ngrams/speech/plot_21_noisy_channel.py

1977 -- Perplexity
------------------

Speech recognition at IBM needed a way to say how hard a recognition task
was, and whether a language model helped, without running the whole
recognizer. Frederick Jelinek, Robert Mercer, Lalit Bahl and James Baker
proposed perplexity: the exponential of the model's cross-entropy on
held-out text. A perplexity of 100 means the model is, on average, as
uncertain as if it chose uniformly among 100 words. It became the standard
score of language models, and it still is, though it is comparable only on
the same vocabulary and the same test tokens:

.. math::

   \mathrm{PP} = \exp\Bigl(-\frac{1}{T} \sum_{t=1}^{T} \ln P(w_t \mid h_t)\Bigr)
   = 2^{H}, \qquad H = \text{cross-entropy in bits}.

*Implementation:* :func:`generativeaikit.ngrams.systems.perplexity.perplexity`,
:func:`~generativeaikit.ngrams.systems.perplexity.cross_entropy` and
:func:`~generativeaikit.ngrams.systems.perplexity.log_probs` score any model;
:func:`~generativeaikit.ngrams.systems.perplexity.normalized_perplexity` first
renormalizes models whose scores do not sum to one. The example compares
maximum likelihood, add-one and Kneser-Ney models of orders 1 to 4.

*References:* F. Jelinek, R. L. Mercer, L. R. Bahl and J. K. Baker,
"Perplexity -- a measure of the difficulty of speech recognition tasks",
*Journal of the Acoustical Society of America* 62, S63 (1977),
`DOI <https://doi.org/10.1121/1.2016299>`__.

.. minigallery:: ../../examples/ngrams/information/plot_06_perplexity.py

1980 -- Jelinek-Mercer interpolation
------------------------------------

A trigram estimate is specific but unreliable, and a unigram estimate is
reliable but vague. Jelinek and Mercer mixed them: the interpolated model is
a weighted sum of the maximum-likelihood estimates of every order, defined
recursively. The weights are not set by hand but fitted to *held-out* data by
the EM algorithm, which can only raise the held-out likelihood. Fitting
smoothing parameters on data the counts never saw became a habit of the
field. Jelinek and Mercer also tied separate weights to buckets of context
counts, so frequent contexts trust their own estimate more:

.. math::

   P_{\text{JM}}(w \mid h) = \lambda\, P_{\text{ML}}(w \mid h)
   + (1 - \lambda)\, P_{\text{JM}}(w \mid h'),

where :math:`h'` is :math:`h` without its oldest token.

*Implementation:* :func:`generativeaikit.ngrams.systems.smoothing.jelinek_mercer`
fits one weight per order by EM on a held-out stream, from the
maximum-likelihood levels of
:func:`~generativeaikit.ngrams.systems.smoothing.maximum_likelihood`.
:func:`~generativeaikit.ngrams.systems.smoothing.additive` gives the add-:math:`k`
baseline it replaced.

*References:* F. Jelinek and R. L. Mercer, "Interpolated estimation of
Markov source parameters from sparse data", in E. S. Gelsema and L. N. Kanal
(eds.), *Pattern Recognition in Practice*, North-Holland, 381–397 (1980).

.. minigallery:: ../../examples/ngrams/smoothing/plot_07_jelinek_mercer.py

1987 -- Katz back-off
---------------------

Slava Katz combined Good-Turing with a hierarchy of orders. A seen n-gram
keeps its count, discounted by Good-Turing for small counts and left alone
for counts above :math:`k \approx 5`, which are reliable. The mass freed by
the discounts goes to the unseen n-grams, shared out in proportion to the
lower-order model. Where interpolation always mixes the orders, back-off
uses the lower order only when the higher one has nothing to say. Katz's
model was the standard in speech recognition for a decade:

.. math::

   P_{\text{Katz}}(w \mid h) =
   \begin{cases}
   d_{c}\, \dfrac{c(h w)}{c(h)} & c(h w) > 0, \\[1ex]
   \alpha(h)\, P_{\text{Katz}}(w \mid h') & \text{otherwise},
   \end{cases}

with :math:`\alpha(h)` chosen so that the probabilities after :math:`h` sum
to one.

*Implementation:* :func:`generativeaikit.ngrams.systems.smoothing.katz` computes the
discounts :math:`d_c` from the counts of counts and the back-off weights
from each context's statistics, for any order.

*References:* S. M. Katz, "Estimation of probabilities from sparse data for
the language model component of a speech recognizer", *IEEE Transactions on
Acoustics, Speech, and Signal Processing* 35(3), 400–401 (1987),
`DOI <https://doi.org/10.1109/TASSP.1987.1165125>`__.

.. minigallery:: ../../examples/ngrams/smoothing/plot_08_katz_backoff.py

1990 -- Church and Hanks's word association norms
-------------------------------------------------

Psycholinguists measured word associations by asking people which word came
to mind; lexicographers wanted the same from text. Kenneth Church and
Patrick Hanks scored each ordered pair of words that occur within a few
words of each other by their pointwise mutual information: how much more
often they appear together than independence predicts. High-scoring pairs
are collocations and fixed phrases ("ides of March"), and wider windows pick
up topical associations. The same score, shifted, is what word2vec's
embeddings were later shown to factorize:

.. math::

   I(x, y) = \log_2 \frac{P(x, y)}{P(x)\, P(y)}
   = \log_2 \frac{N\, f(x, y)}{f(x)\, f(y)}.

*Implementation:* :func:`generativeaikit.ngrams.systems.collocations.association_ratios`
counts ordered pairs within a window and drops pairs seen fewer than
``min_count`` times, where the ratio is unstable.

*References:* K. W. Church and P. Hanks, "Word association norms, mutual
information, and lexicography", *Computational Linguistics* 16(1), 22–29
(1990), `ACL Anthology <https://aclanthology.org/J90-1003/>`__.

.. minigallery:: ../../examples/ngrams/classes/plot_09_church_hanks.py

1990 -- Manber and Myers's suffix arrays
----------------------------------------

Suffix trees answer "where does this string occur?" in time proportional to
its length, but they take many times the memory of the text. Udi Manber and
Gene Myers kept only the sorted order of the suffixes: an array of
:math:`N` integers. All the occurrences of any pattern are then one
contiguous block, found by binary search. They sorted the suffixes by
*prefix doubling*, ranking them by their first :math:`2^k` tokens in
:math:`\log N` rounds. Kasai and co-authors added the longest-common-prefix
array in linear time in 2001, which turns the array into a tool for counting
repeats:

.. math::

   \text{rank}_{2k}(i) = \operatorname{rank}\bigl(\text{rank}_k(i),\, \text{rank}_k(i + k)\bigr),
   \qquad c(p) = \bigl|\{\, i : p \preceq \text{suffix}_{\text{SA}[i]} \,\}\bigr|.

*Implementation:* :func:`generativeaikit.ngrams.systems.suffix_array.build_suffix_array`
sorts by prefix doubling,
:func:`~generativeaikit.ngrams.systems.suffix_array.suffix_range` and
:func:`~generativeaikit.ngrams.systems.suffix_array.count_occurrences` find the
block of a phrase, and :func:`~generativeaikit.ngrams.systems.suffix_array.lcp_array`
computes Kasai's array.

*References:* U. Manber and G. Myers, "Suffix arrays: a new method for
on-line string searches", *Proceedings of the First ACM-SIAM Symposium on
Discrete Algorithms*, 319–327 (1990); journal version in *SIAM Journal on
Computing* 22(5), 935–948 (1993),
`DOI <https://doi.org/10.1137/0222058>`__; T. Kasai, G. Lee, H. Arimura,
S. Arikawa and K. Park, "Linear-time longest-common-prefix computation in
suffix arrays and its applications", *CPM 2001*, LNCS 2089, 181–192,
`DOI <https://doi.org/10.1007/3-540-48194-X_17>`__.

.. minigallery:: ../../examples/ngrams/suffix_arrays/plot_10_suffix_arrays.py

1990 -- The cache language model
--------------------------------

An n-gram model forgets everything older than :math:`n - 1` words, yet texts
repeat themselves: a name or a rare word, once used, is likely to return soon.
Roland Kuhn and Renato De Mori added a short-term memory. Their cache keeps the
recent words, and its frequencies are mixed with the n-gram model:

.. math::

   P(w_t \mid w_1 \dots w_{t-1}) = (1 - \lambda)\, P_{\text{n-gram}}(w_t \mid h_t)
   + \lambda\, \frac{c_K(w_t)}{K},

where :math:`c_K` counts the last :math:`K` words. The original kept one cache
per part of speech; the version here uses a single one. It was an early model
that adapted to the text in front of it, which transformers now do by attending to
their context.

*Implementation:* :func:`generativeaikit.ngrams.systems.cache.cache_probabilities`
mixes any model of this subpackage with the frequencies from
:func:`~generativeaikit.ngrams.systems.cache.cache_frequencies`. The example measures
how strongly words cluster, and a cache of 200 words lowers the perplexity of a
modified Kneser-Ney trigram by an eighth.

*References:* R. Kuhn and R. De Mori, "A cache-based natural language model for
speech recognition", *IEEE Transactions on Pattern Analysis and Machine
Intelligence* 12(6), 570–583 (1990),
`DOI <https://doi.org/10.1109/34.56193>`__.

.. minigallery:: ../../examples/ngrams/speech/plot_23_cache_model.py

1991 -- PPM and Witten-Bell smoothing
-------------------------------------

A data compressor that learns while it reads meets the zero-count problem at
every new symbol. John Cleary and Ian Witten's *prediction by partial matching*
(PPM, 1984) predicts each symbol from the longest context seen before. If the
symbol is new in that context, the coder sends an *escape* and tries a shorter
one. The open question was how probable an escape should be. Alistair Moffat's
method C, and then Witten and Timothy Bell's study of this "zero-frequency
problem", gave the answer that stuck: new symbols are as likely as they have
been so far. If :math:`T(h)` distinct symbols followed :math:`h`, a new one
appeared :math:`T(h)` times. Used to interpolate orders, the estimate is known
as Witten-Bell smoothing:

.. math::

   P_{\text{WB}}(w \mid h) =
   \frac{c(h w) + T(h)\, P_{\text{WB}}(w \mid h')}{c(h) + T(h)}.

Compression and language modelling are the same problem, as Shannon's entropy
implied: a better predictor is a shorter code.

*Implementation:* :func:`generativeaikit.ngrams.systems.ppm.ppm_code_lengths`
gives the bits that PPM spends on each symbol with escape method A or C, and
:func:`generativeaikit.ngrams.systems.smoothing.witten_bell` is the language model.
The example compresses 99,000 characters of Shakespeare below ``zlib`` and
``bz2``, then shows that on sparse word counts Witten-Bell trails Katz and
Kneser-Ney.

*References:* J. G. Cleary and I. H. Witten, "Data compression using adaptive
coding and partial string matching", *IEEE Transactions on Communications* 32(4),
396–402 (1984), `DOI <https://doi.org/10.1109/TCOM.1984.1096090>`__.
A. Moffat, "Implementing the PPM data compression scheme", *IEEE Transactions on
Communications* 38(11), 1917–1921 (1990),
`DOI <https://doi.org/10.1109/26.61469>`__. I. H. Witten and T. C. Bell,
"The zero-frequency problem: estimating the probabilities of novel events in
adaptive text compression", *IEEE Transactions on Information Theory* 37(4),
1085–1094 (1991), `DOI <https://doi.org/10.1109/18.87000>`__.

.. minigallery:: ../../examples/ngrams/smoothing/plot_20_ppm_witten_bell.py

1992 -- Brown clustering
------------------------

A word bigram model over a vocabulary of :math:`V` words has :math:`V^2`
parameters, most of them never seen. Peter Brown and colleagues at IBM
grouped the words into classes and predicted through them. They chose the
classes to keep as much as possible of the mutual information between
adjacent classes, merging greedily the pair whose merge loses the least.
The classes came out syntactic and semantic without any labels: days of the
week, verbs of motion, determiners. The merge order is a binary tree, and
its bit strings were standard features in taggers and parsers until word
embeddings replaced them:

.. math::

   P(w_t \mid w_{t-1}) = P(w_t \mid c_t)\, P(c_t \mid c_{t-1}),
   \qquad
   I(C_1; C_2) = \sum_{c, c'} p(c, c') \log_2 \frac{p(c, c')}{p_l(c)\, p_r(c')}.

*Implementation:* :func:`generativeaikit.ngrams.systems.brown.brown_clusters` runs
the windowed algorithm, with
:func:`~generativeaikit.ngrams.systems.brown.merge_losses` scoring every candidate
merge at once, and
:func:`~generativeaikit.ngrams.systems.brown.class_bigram_model` builds the class
model. The example clusters the 1000 most frequent words into 50 classes.

*References:* P. F. Brown, V. J. Della Pietra, P. V. deSouza, J. C. Lai and
R. L. Mercer, "Class-based n-gram models of natural language",
*Computational Linguistics* 18(4), 467–479 (1992),
`ACL Anthology <https://aclanthology.org/J92-4003/>`__.

.. minigallery:: ../../examples/ngrams/classes/plot_11_brown_clusters.py

1994 -- Absolute discounting
----------------------------

Good-Turing and Katz correct every count separately, from noisy counts of
counts. Hermann Ney, Ute Essen and Reinhard Kneser saw that the corrections are
nearly all the same size: compared with fresh text, a bigram seen 2, 3 or 7
times was seen about one time too many. So they subtracted one constant
:math:`D` from every count and gave what it freed to the lower order:

.. math::

   P(w \mid h) = \frac{\max(c(h w) - D, 0)}{c(h)}
   + \frac{D\, T(h)}{c(h)}\, P(w \mid h'),
   \qquad D = \frac{N_1}{N_1 + 2 N_2},

where :math:`T(h)` is the number of distinct words seen after :math:`h` and
:math:`N_r` the number of n-grams seen :math:`r` times. Leaving out each token in
turn and predicting it from the rest gives the estimate of :math:`D`, with no
held-out data. Kneser-Ney smoothing keeps this formula and changes only the
lower order.

*Implementation:* :func:`generativeaikit.ngrams.systems.smoothing.absolute_discounting`
estimates one :math:`D` per order or takes a given one. The example measures the
discount directly by comparing two halves of the corpus, then places the method
between Katz and Kneser-Ney.

*References:* H. Ney, U. Essen and R. Kneser, "On structuring probabilistic
dependences in stochastic language modelling", *Computer Speech & Language* 8(1),
1–38 (1994), `DOI <https://doi.org/10.1006/csla.1994.1001>`__.

.. minigallery:: ../../examples/ngrams/smoothing/plot_19_absolute_discounting.py

1995 -- Kneser-Ney smoothing
----------------------------

Reinhard Kneser and Hermann Ney noticed that the lower-order distribution in
a back-off model is used only when the higher-order n-gram is unseen, so it
should be built for that case. "Francisco" is frequent, but nearly always
after "San". After a new context it is unlikely, though its unigram
frequency says otherwise. Kneser-Ney's lower order counts how many
different contexts a word follows, the *continuation* count, instead of how
often it occurs. Combined with the absolute discounting of the previous
entry and interpolation, it became the best n-gram smoothing:

.. math::

   P_{\text{KN}}(w \mid h) = \frac{\max(c(h w) - D, 0)}{c(h)}
   + \frac{D\, N_{1+}(h\, \bullet)}{c(h)}\, P_{\text{KN}}(w \mid h'),
   \qquad
   P_{\text{cont}}(w) = \frac{N_{1+}(\bullet\, w)}{N_{1+}(\bullet\, \bullet)}.

*Implementation:* :func:`generativeaikit.ngrams.systems.smoothing.kneser_ney` with
``modified=False`` builds interpolated Kneser-Ney of any order from the
continuation counts of :func:`~generativeaikit.ngrams.systems.counts.continuation_table`.
The example shows the frequent but context-bound words that the continuation
count demotes.

*References:* R. Kneser and H. Ney, "Improved backing-off for M-gram
language modeling", *Proceedings of ICASSP 1995*, vol. 1, 181–184 (1995),
`DOI <https://doi.org/10.1109/ICASSP.1995.479394>`__.

.. minigallery:: ../../examples/ngrams/smoothing/plot_12_kneser_ney.py

1996 -- Maximum-entropy language models
---------------------------------------

An n-gram model uses one kind of evidence, the last few words as a block. Adding
a topic, a word further back or a grammatical class means a longer block and
sparser counts. Adam Berger, Stephen Della Pietra and Vincent Della Pietra, and
Ronald Rosenfeld for adaptive language models, took Jaynes's principle instead:
choose the distribution with the highest entropy among those that give every
*feature* :math:`f_i(h, w)` its observed frequency. The features may overlap
freely, and the solution is a softmax of a linear score:

.. math::

   P(w \mid h) = \frac{1}{Z(h)} \exp \sum_i \lambda_i f_i(h, w).

The weights also maximize the likelihood, and *generalized iterative scaling*
(Darroch and Ratcliff, 1972) finds them without ever lowering it. The output layer
of a neural language model has the same form, with learned features in place of
chosen ones.

*Implementation:* :func:`generativeaikit.ngrams.systems.maxent.train_maxent`
fits a model whose features are pairs of tokens at chosen distances, and returns
a :class:`~generativeaikit.ngrams.core.base.MaxEntModel`. The example works on
letters: a second feature improves clearly on the bigram at little cost, while
a trigram, which sees the two letters jointly, does better still with about
four times as many parameters. Rosenfeld's long-distance word triggers are not
reproduced.

*References:* A. L. Berger, S. A. Della Pietra and V. J. Della Pietra, "A maximum
entropy approach to natural language processing", *Computational Linguistics*
22(1), 39–71 (1996), `ACL Anthology <https://aclanthology.org/J96-1002/>`__.
R. Rosenfeld, "A maximum entropy approach to adaptive statistical language
modelling", *Computer Speech & Language* 10(3), 187–228 (1996),
`DOI <https://doi.org/10.1006/csla.1996.0011>`__. J. N. Darroch and
D. Ratcliff, "Generalized iterative scaling for log-linear models", *Annals of
Mathematical Statistics* 43(5), 1470–1480 (1972),
`DOI <https://doi.org/10.1214/aoms/1177692379>`__.

.. minigallery:: ../../examples/ngrams/speech/plot_22_maximum_entropy.py

1998 -- Chen and Goodman's empirical study
------------------------------------------

By the mid-1990s there were a dozen smoothing methods and no fair comparison
of them. Stanley Chen and Joshua Goodman compared them all on several
corpora, over training sets from thousands to tens of millions of words.
Interpolated Kneser-Ney won almost everywhere. They improved it further with
*modified* Kneser-Ney, which uses three discounts, for n-grams seen once,
twice and three or more times, estimated in closed form from the counts of
counts. Their report settled the question for the n-gram era, and modified
Kneser-Ney was the default of toolkits such as SRILM and KenLM:

.. math::

   Y = \frac{N_1}{N_1 + 2 N_2}, \qquad
   D_1 = 1 - 2Y\frac{N_2}{N_1}, \quad
   D_2 = 2 - 3Y\frac{N_3}{N_2}, \quad
   D_{3+} = 3 - 4Y\frac{N_4}{N_3}.

*Implementation:* :func:`generativeaikit.ngrams.systems.smoothing.kneser_ney_discounts`
computes the three discounts and
:func:`~generativeaikit.ngrams.systems.smoothing.compare_smoothing` repeats the
study in miniature: every method in
:data:`~generativeaikit.ngrams.systems.smoothing.SMOOTHING_METHODS`, trained on
growing fractions of Shakespeare and scored on the validation split.

*References:* S. F. Chen and J. Goodman, "An empirical study of smoothing
techniques for language modeling", *Proceedings of ACL 1996*, 310–318,
`ACL Anthology <https://aclanthology.org/P96-1041/>`__; extended as Technical
Report TR-10-98, Harvard University (1998), and in *Computer Speech &
Language* 13(4), 359–394 (1999),
`DOI <https://doi.org/10.1006/csla.1999.0128>`__.

.. minigallery:: ../../examples/ngrams/smoothing/plot_13_chen_goodman.py

2003 -- Bengio's neural probabilistic language model
----------------------------------------------------

An n-gram model treats "cat" and "dog" as unrelated symbols, so what it
learns about one never helps the other. Yoshua Bengio, Réjean Ducharme,
Pascal Vincent and Christian Jauvin gave every word a learned vector, fed the
vectors of the context through a small neural network, and trained the
whole thing on the log-likelihood. Similar words get similar vectors, so a
sentence never seen can still be likely if it resembles seen ones. The model
beat the best n-grams on perplexity, and a mixture of the two beat both.
Word embeddings, and every neural language model since, descend from it:

.. math::

   x = \bigl[C(w_{t-1}), \dots, C(w_{t-n+1})\bigr], \qquad
   y = b + W x + U \tanh(d + H x), \qquad
   P(w_t \mid h) = \operatorname{softmax}(y)_{w_t}.

*Implementation:* :func:`generativeaikit.ngrams.systems.nplm.init_nplm` creates an
:class:`~generativeaikit.ngrams.core.base.NPLM`,
:func:`~generativeaikit.ngrams.systems.nplm.nplm_loss` and
:func:`~generativeaikit.ngrams.systems.nplm.nplm_gradients` are the hand-written
forward and backward passes, checked against central differences from
:func:`generativeaikit.ngrams.utils.gradcheck.numerical_gradient`, and
:func:`~generativeaikit.ngrams.systems.nplm.train_nplm` runs minibatch SGD. The
example's model has 82,056 parameters over a 1000-word vocabulary.

*References:* Y. Bengio, R. Ducharme, P. Vincent and C. Jauvin, "A neural
probabilistic language model", *Journal of Machine Learning Research* 3,
1137–1155 (2003), `JMLR <https://www.jmlr.org/papers/v3/bengio03a.html>`__.

.. minigallery:: ../../examples/ngrams/classes/plot_14_bengio_nplm.py

2006 -- The hierarchical Pitman-Yor language model
--------------------------------------------------

Kneser-Ney worked, but nobody could say why its odd recipe of discounts and
continuation counts was right. Yee Whye Teh gave it a Bayesian explanation.
Each context has a Pitman-Yor process whose base distribution is that of the
context one token shorter, a hierarchy down to the uniform distribution.
The Pitman-Yor process produces the power-law frequencies of Zipf's law. In
its Chinese-restaurant representation, the predictive probability is
interpolated Kneser-Ney when each word sits at one table per context, so
Kneser-Ney is an approximate inference in this model. Teh's Gibbs sampler
over the seating beat it:

.. math::

   P(w \mid u) = \frac{c_{uw} - d\, t_{uw}}{\theta + c_{u\cdot}}
   + \frac{\theta + d\, t_{u\cdot}}{\theta + c_{u\cdot}}\, P(w \mid \pi(u)).

*Implementation:* :func:`generativeaikit.ngrams.systems.pitman_yor.hpylm` runs the
Gibbs sampler over the seating arrangements, with Teh's auxiliary-variable
updates for the discounts :math:`d` and strengths :math:`\theta`, and
returns the predictive model with its sampled hyperparameters.

*References:* Y. W. Teh, "A hierarchical Bayesian language model based on
Pitman-Yor processes", *Proceedings of COLING/ACL 2006*, 985–992 (2006),
`ACL Anthology <https://aclanthology.org/P06-1124/>`__.

.. minigallery:: ../../examples/ngrams/smoothing/plot_15_hierarchical_pitman_yor.py

2007 -- Stupid backoff
----------------------

Google's machine translation system wanted language models trained on
trillions of words of web text, spread over hundreds of machines. Computing
Kneser-Ney's normalizers at that scale was expensive. Thorsten Brants,
Ashok Popat, Peng Xu, Franz Och and Jeffrey Dean dropped normalization
altogether. A seen n-gram scores its relative frequency, and an unseen one
backs off with a fixed factor of 0.4. The scores are not probabilities, but
with enough data they translated as well as Kneser-Ney and kept improving
as data grew, a lesson in scale that language modelling would learn again:

.. math::

   S(w \mid h) =
   \begin{cases}
   \dfrac{c(h w)}{c(h)} & c(h w) > 0, \\[1ex]
   \alpha\, S(w \mid h') & \text{otherwise},
   \end{cases}
   \qquad \alpha = 0.4, \quad S(w) = \frac{c(w)}{N}.

*Implementation:* :func:`generativeaikit.ngrams.systems.smoothing.stupid_backoff`
builds the score and
:func:`~generativeaikit.ngrams.systems.perplexity.normalized_perplexity` renormalizes
it over the vocabulary so it can be compared with the other methods. On
200,000 words it loses to Kneser-Ney: its advantage needs web-scale data.

*References:* T. Brants, A. C. Popat, P. Xu, F. J. Och and J. Dean, "Large
language models in machine translation", *Proceedings of EMNLP-CoNLL 2007*,
858–867 (2007), `ACL Anthology <https://aclanthology.org/D07-1090/>`__.

.. minigallery:: ../../examples/ngrams/smoothing/plot_16_stupid_backoff.py

2024 -- Infini-gram
-------------------

Neural models had long since replaced n-grams, but Jiacheng Liu, Sewon Min,
Luke Zettlemoyer, Yejin Choi and Hannaneh Hajishirzi asked whether n-grams
had simply been too short and trained on too little. They built suffix
arrays over 1.4 trillion tokens (5 trillion in a later release), which count
any n-gram in milliseconds. With them, the history need not be cut at all.
The :math:`\infty`-gram backs off from the whole history to its longest
suffix that occurs in the corpus. Its argmax predicts the next token about
47% of the time, and interpolating it with neural models cuts their
perplexity by up to 73%:

.. math::

   P_\infty(w \mid h) = \frac{c(h' w)}{c(h')}, \qquad
   h' = \text{the longest suffix of } h \text{ with } c(h') > 0.

*Implementation:* :func:`generativeaikit.ngrams.systems.suffix_array.infinigram`
finds the effective :math:`n` at every position by binary search in the
suffix array and returns the :math:`\infty`-gram's probabilities and
predictions. On Shakespeare the typical match is three tokens, long matches
are rare but predict well, and interpolation helps a unigram model but not a
4-gram Kneser-Ney model, which stands in for the neural model: the method's
gains need its corpus size.

*References:* J. Liu, S. Min, L. Zettlemoyer, Y. Choi and H. Hajishirzi,
"Infini-gram: Scaling unbounded n-gram language models to a trillion
tokens", *Conference on Language Modeling (COLM)* (2024),
`arXiv:2401.17377 <https://arxiv.org/abs/2401.17377>`__.

.. minigallery:: ../../examples/ngrams/suffix_arrays/plot_17_infinigram.py
