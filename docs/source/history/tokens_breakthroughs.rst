Tokenization: breakthroughs
===========================

.. include:: /_generated/nav/tokens.rst

.. epigraph::

   "You shall know a word by the company it keeps."
   -- J. R. Firth, *A Synopsis of Linguistic Theory, 1930-1955*, 1957

A language model reads integers, not text, so two questions come before any
network: how to cut text into units, and how to turn each unit into a
vector. The two questions have separate histories that meet in modern
models. The vectors came first. Linguists argued in the 1950s that a word's
meaning shows in the words around it, information retrieval turned that
into matrix factorization in 1990, and between 2008 and 2017 neural and
count-based methods learned dense word vectors from raw text, together with
the analogies and the social biases those vectors encode. The units came
later. Whole words leave every rare or new word out of the vocabulary, so
from 2012 to 2020 subword schemes (WordPiece, byte pair encoding, the
unigram language model, SentencePiece, byte-level BPE) settled on a fixed
vocabulary of frequent pieces that can spell anything. Since then the
question has been whether tokenization is needed at all: byte models drop
it, glitch tokens show what goes wrong when tokenizer and model are trained
on different data, and entropy-based byte patches let the model choose its
own units.

This chronology traces the ideas behind :mod:`generativeaikit.tokens`, from Harris's
distributional hypothesis of 1954 to the Byte Latent Transformer of 2024.
Throughout, a tokenizer maps a string :math:`x` to ids
:math:`(t_1, \dots, t_n)` with :math:`\operatorname{decode}(\operatorname{encode}(x)) = x`
whenever the vocabulary covers :math:`x`, and an embedding is a matrix
:math:`E \in \mathbb{R}^{V \times d}` with one row per vocabulary entry.
Every system is a toy trained in seconds on the bundled Shakespeare corpus:
vocabularies of a few thousand entries, vectors of 20-24 dimensions and no
pretrained data. The information-theoretic background (entropy, mutual
information, coding) is taught in mathematicskit, and the count-based
language models that share these corpora are in :mod:`generativeaikit.ngrams`.

.. contents:: Timeline
   :local:
   :depth: 1

1954 -- Harris's distributional hypothesis
------------------------------------------

Structural linguists wanted to describe language from observable data
alone, without appeal to meaning. Zellig Harris proposed that the
distribution of a word, the set of environments it occurs in, is such
data, and that words with similar distributions have similar meanings.
Turned into arithmetic, a word becomes its row of co-occurrence counts
:math:`c(w, c)` within a window, and positive pointwise mutual information
keeps only the associations stronger than chance:

.. math::

   \operatorname{PPMI}(w, c) = \max\Big(0,\ \log \frac{P(w, c)}{P(w)\, P_\alpha(c)}\Big),
   \qquad P_\alpha(c) \propto c(c)^{\alpha}.

*Implementation:* :func:`generativeaikit.tokens.systems.distributional.build_vocab`
and :func:`~generativeaikit.tokens.systems.distributional.cooccurrence` count windows,
:func:`~generativeaikit.tokens.systems.distributional.ppmi` applies the weighting with
the context smoothing :math:`\alpha = 0.75` of Levy, Goldberg and Dagan
(2015), and :func:`~generativeaikit.tokens.systems.distributional.ppmi_embeddings`
returns the rows as :class:`~generativeaikit.tokens.core.base.Embeddings`. Harris
wrote no formula; the PPMI form is the later standard reading of his idea.

*References:* Z. S. Harris, "Distributional structure", *Word* 10(2-3),
146-162 (1954), `DOI <https://doi.org/10.1080/00437956.1954.11659520>`__.

.. minigallery:: ../../examples/tokens/embeddings/plot_01_distributional.py

1990 -- Latent semantic analysis
--------------------------------

Keyword search misses documents that use a synonym of the query. Scott
Deerwester, Susan Dumais, George Furnas, Thomas Landauer and Richard
Harshman factorized the term-document matrix :math:`X` with a truncated
singular value decomposition. The :math:`k` latent dimensions merge terms
that occur in similar documents, so a query matches documents with which it
shares no word. By the Eckart-Young theorem the truncation is the best
rank-:math:`k` approximation:

.. math::

   X_k = U_k \Sigma_k V_k^\top = \arg\min_{\operatorname{rank} Y \le k} \lVert X - Y \rVert_F,
   \qquad \lVert X - X_k \rVert_F^2 = \sum_{i > k} \sigma_i^2.

*Implementation:* :func:`generativeaikit.tokens.systems.lsa.term_document` counts
words per document, :func:`~generativeaikit.tokens.systems.lsa.log_entropy` applies
the log-entropy weighting of Dumais (1991),
:func:`~generativeaikit.tokens.systems.lsa.rank_k` truncates and
:func:`~generativeaikit.tokens.systems.lsa.lsa` returns the rows of
:math:`U_k \Sigma_k` as word vectors. The documents are 300-word chunks of
Shakespeare rather than a library of abstracts, and the SVD is NumPy's
dense one.

*References:* S. Deerwester, S. T. Dumais, G. W. Furnas, T. K. Landauer and
R. Harshman, "Indexing by latent semantic analysis", *Journal of the
American Society for Information Science* 41(6), 391-407 (1990).

.. minigallery:: ../../examples/tokens/embeddings/plot_02_lsa.py

1994 -- Gage's byte pair encoding
---------------------------------

Philip Gage wanted a compressor that was simple and decompressed fast.
Byte pair encoding repeatedly replaces the most frequent pair of adjacent
bytes by a byte that does not occur in the data, recording the substitution
in a table; decompression undoes the table in reverse order. A pair seen
:math:`n` times saves :math:`n` bytes of data and costs a 3-byte table
entry:

.. math::

   (a, b)^\star = \arg\max_{(a, b)} \operatorname{count}(a b),
   \qquad \Delta \text{size} = -\operatorname{count}(a b) + 3.

Two decades later the same greedy merge, run on characters with a growing
alphabet instead of free bytes, became the subword tokenizer of most
language models.

*Implementation:* :func:`generativeaikit.tokens.systems.compression.bpe_compress` and
:func:`~generativeaikit.tokens.systems.compression.bpe_decompress` work on one block
and return a :class:`~generativeaikit.tokens.core.base.Compressed` record. Gage's C
code split the input into blocks and used a hash table for the pair counts;
here the whole input is one block and the counts are recomputed each round.

*References:* P. Gage, "A new algorithm for data compression", *The C Users
Journal* 12(2), 23-38 (1994).

.. minigallery:: ../../examples/tokens/subwords/plot_01_gage_compression.py

2008 -- Collobert and Weston's shared embeddings
------------------------------------------------

NLP pipelines engineered separate features for tagging, chunking and
semantic roles. Ronan Collobert and Jason Weston trained one network for
all of them, whose first layer is a lookup table of word vectors. The
table is learned without labels from a ranking task: a window :math:`s` of
real text must score higher than the same window with its centre word
replaced by a random word :math:`w`, by a margin:

.. math::

   \mathcal{L} = \sum_{s} \sum_{w \in V} \max\big(0,\ 1 - f(s) + f(s^{w})\big).

This made pre-trained word embeddings a reusable component.

*Implementation:* :func:`generativeaikit.tokens.systems.cw.train_cw` trains a
:class:`~generativeaikit.tokens.systems.cw.WindowScorer` (lookup, one tanh layer,
linear score) by SGD with hand-written gradients, checked against finite
differences by :func:`~generativeaikit.tokens.utils.gradcheck.numerical_gradient`;
:func:`~generativeaikit.tokens.systems.cw.cw_loss` is the hinge. One random
corruption per window replaces the sum over the vocabulary, and the model
trains for 1500 steps instead of weeks.

*References:* R. Collobert and J. Weston, "A unified architecture for
natural language processing: deep neural networks with multitask
learning", *Proceedings of ICML 2008*, 160-167 (2008),
`DOI <https://doi.org/10.1145/1390156.1390177>`__.

.. minigallery:: ../../examples/tokens/embeddings/plot_03_collobert_weston.py

2012 -- WordPiece
-----------------

Voice search for Japanese and Korean needed a vocabulary for languages
without spaces between words and with thousands of characters. Mike
Schuster and Kaisuke Nakajima grew a vocabulary of pieces by merging the
pair of units that most increases the likelihood of the training data
under a unigram model of the pieces. For a pair :math:`(a, b)` the gain is
monotone in the score

.. math::

   \operatorname{score}(a, b) = \frac{c(ab)}{c(a)\, c(b)},

which prefers pairs whose parts rarely occur apart. BERT later used
WordPiece with ``##`` marking pieces that continue a word, encoded by
greedy longest match.

*Implementation:* :func:`generativeaikit.tokens.systems.wordpiece.train_wordpiece`
merges by the likelihood score and returns a
:class:`~generativeaikit.tokens.systems.wordpiece.WordPieceTokenizer` that encodes by
BERT's greedy longest match, with
:data:`~generativeaikit.tokens.systems.wordpiece.UNK_PIECE` for words it cannot cut.
The original segmented unspaced text with a language model; here the text
is split on whitespace first.

*References:* M. Schuster and K. Nakajima, "Japanese and Korean voice
search", *2012 IEEE International Conference on Acoustics, Speech and
Signal Processing*, 5149-5152 (2012),
`DOI <https://doi.org/10.1109/ICASSP.2012.6289079>`__.

.. minigallery:: ../../examples/tokens/subwords/plot_02_wordpiece.py

2013 -- word2vec
----------------

Neural language models learned good word vectors but spent most of their
time on the softmax over the vocabulary. Tomas Mikolov, Kai Chen, Greg
Corrado and Jeffrey Dean removed the hidden layer and, with Ilya Sutskever,
replaced the softmax by negative sampling: skip-gram learns word vectors
:math:`v_w` and context vectors :math:`u_c` so that a logistic classifier
separates observed (word, context) pairs from :math:`k` noise words drawn
from the smoothed unigram distribution:

.. math::

   \mathcal{L}(w, c) = -\log\sigma(u_c^\top v_w)
   - \sum_{i=1}^{k} \log\sigma(-u_{n_i}^\top v_w),
   \qquad n_i \sim P(w)^{3/4}.

Frequent words are also subsampled. Levy and Goldberg (2014) showed that
the optimum factorizes a shifted PMI matrix, which ties word2vec back to
counting.

*Implementation:* :func:`generativeaikit.tokens.systems.word2vec.train_word2vec`
runs the shared trainer :func:`~generativeaikit.tokens.utils.sgns.train_sgns` over
pairs from :func:`~generativeaikit.tokens.utils.sgns.skipgram_pairs`, with negatives
from :func:`~generativeaikit.tokens.utils.sgns.negative_sampling` and the
subsampling of :func:`~generativeaikit.tokens.utils.sgns.keep_probability`. It uses
mini-batches and a fixed window instead of Hogwild SGD and a randomly
shrunk window, on 160k tokens instead of billions.

*References:* T. Mikolov, I. Sutskever, K. Chen, G. Corrado and J. Dean,
"Distributed representations of words and phrases and their
compositionality", *Advances in Neural Information Processing Systems* 26,
3111-3119 (2013), `arXiv:1310.4546 <https://arxiv.org/abs/1310.4546>`__.

.. minigallery:: ../../examples/tokens/embeddings/plot_04_word2vec.py

2013 -- Linear regularities and analogies
-----------------------------------------

Tomas Mikolov, Wen-tau Yih and Geoffrey Zweig found that relations appear
as roughly constant vector offsets: the vector from *man* to *woman* is
close to the one from *king* to *queen*. An analogy "a is to b as c is to
?" is then answered by the word closest to :math:`b - a + c`, which on unit
vectors is 3CosAdd:

.. math::

   d^\star = \arg\max_{d \notin \{a, b, c\}}
   \cos(d, b) - \cos(d, a) + \cos(d, c).

Analogy benchmarks became the standard intrinsic test of embeddings, and
Levy and Goldberg (2014) showed that much of the effect is plain
similarity.

*Implementation:* :func:`generativeaikit.tokens.systems.analogy.analogy` returns the
top answers and :func:`~generativeaikit.tokens.systems.analogy.analogy_rank` the
rank of the expected one. Vectors from one small corpus rarely rank the
answer first, so the example reports ranks against a random baseline
instead of benchmark accuracy.

*References:* T. Mikolov, W. Yih and G. Zweig, "Linguistic regularities in
continuous space word representations", *Proceedings of NAACL-HLT 2013*,
746-751 (2013).

.. minigallery:: ../../examples/tokens/embeddings/plot_05_analogies.py

2014 -- GloVe
-------------

Count methods use global statistics; prediction methods like word2vec
learn better analogies. Jeffrey Pennington, Richard Socher and Christopher
Manning argued that meaning lives in ratios of co-occurrence probabilities
and fitted vectors directly to the log counts by weighted least squares,
over the non-zero cells of the co-occurrence matrix :math:`X`:

.. math::

   J = \sum_{X_{ij} > 0} f(X_{ij})
   \big(w_i^\top \tilde w_j + b_i + \tilde b_j - \log X_{ij}\big)^2,
   \qquad f(x) = \min\big(1, (x / x_{\max})^{\alpha}\big).

*Implementation:* :func:`generativeaikit.tokens.systems.glove.train_glove` minimizes
:func:`~generativeaikit.tokens.systems.glove.glove_loss` with AdaGrad and
hand-written gradients, weighting by
:func:`~generativeaikit.tokens.systems.glove.glove_weight`, and returns
:math:`w + \tilde w`. The example uses :math:`x_{\max} = 10` instead of
100 because Shakespeare's counts are small.

*References:* J. Pennington, R. Socher and C. D. Manning, "GloVe: global
vectors for word representation", *Proceedings of EMNLP 2014*, 1532-1543
(2014), `DOI <https://doi.org/10.3115/v1/D14-1162>`__.

.. minigallery:: ../../examples/tokens/embeddings/plot_06_glove.py

2016 -- Sennrich's subword units
--------------------------------

Neural translation used vocabularies of 30k-50k words and mapped
everything else to one unknown symbol, so names, compounds and rare
inflections were lost. Rico Sennrich, Barry Haddow and Alexandra Birch
ran Gage's merge loop on characters within words: start from characters
plus an end-of-word marker, and repeatedly add the most frequent adjacent
pair of symbols as a new symbol,

.. math::

   (a, b)^\star = \arg\max_{(a, b)} \sum_{w} c(w)\, \#_{ab}(w),
   \qquad V \leftarrow V \cup \{ab\},

for a fixed number of merges. Encoding replays the merges in order, so
any word over the base alphabet can be spelled, and frequent words stay
whole.

*Implementation:* :func:`generativeaikit.tokens.systems.bpe.train_bpe` learns the
merges and returns a :class:`~generativeaikit.tokens.systems.bpe.BPETokenizer`,
whose characters never seen in training map to
:data:`~generativeaikit.tokens.systems.bpe.UNK`. The pre-tokenizers of
:data:`~generativeaikit.tokens.utils.text.PRETOKENIZERS` split the text first; the
merges are applied by a greedy replay rather than the original's
regular-expression loop.

*References:* R. Sennrich, B. Haddow and A. Birch, "Neural machine
translation of rare words with subword units", *Proceedings of ACL 2016*,
1715-1725 (2016), `DOI <https://doi.org/10.18653/v1/P16-1162>`__.

.. minigallery:: ../../examples/tokens/subwords/plot_03_sennrich_bpe.py

2016 -- Measuring and removing bias in embeddings
-------------------------------------------------

Embeddings learn the associations of their corpus, including social ones:
in vectors trained on news, "man is to computer programmer as woman is to
homemaker". Tolga Bolukbasi, Kai-Wei Chang, James Zou, Venkatesh Saligrama
and Adam Kalai estimated a gender direction :math:`g` as the top principal
component of defining-pair differences, measured the bias of a word as
:math:`|\cos(w, g)|`, and removed it from words that should be neutral,

.. math::

   w \leftarrow \frac{w - (w^\top g)\, g}{\lVert w - (w^\top g)\, g \rVert},

then equalized each defining pair so both are equidistant from every
neutral word. Gonen and Goldberg (2019) showed that the bias remains
recoverable from neighbourhoods afterwards: the projection hides the
direction, not the association.

*Implementation:* :func:`generativeaikit.tokens.systems.debias.bias_direction`,
:func:`~generativeaikit.tokens.systems.debias.direct_bias`,
:func:`~generativeaikit.tokens.systems.debias.neutralize` and
:func:`~generativeaikit.tokens.systems.debias.equalize` follow the paper's hard
debiasing. The neutral words are chosen by hand rather than by the paper's
trained classifier, and the corpus is Shakespeare rather than news.

*References:* T. Bolukbasi, K.-W. Chang, J. Zou, V. Saligrama and A. Kalai,
"Man is to computer programmer as woman is to homemaker? Debiasing word
embeddings", *Advances in Neural Information Processing Systems* 29,
4349-4357 (2016), `arXiv:1607.06520 <https://arxiv.org/abs/1607.06520>`__.

.. minigallery:: ../../examples/tokens/embeddings/plot_07_debiasing.py

2017 -- fastText subword vectors
--------------------------------

word2vec gives every word its own vector, so rare words get poor ones and
unseen words none, which hurts most in morphologically rich languages.
Piotr Bojanowski, Edouard Grave, Armand Joulin and Tomas Mikolov
represented a word as the sum of vectors for its character n-grams, with
``<`` and ``>`` marking the word boundaries and the n-grams hashed into a
fixed number of buckets, trained with the skip-gram loss:

.. math::

   v_w = z_w + \sum_{g \in G(w)} z_{h(g)},
   \qquad s(w, c) = u_c^\top v_w.

*Implementation:* :func:`generativeaikit.tokens.systems.fasttext.char_ngrams`
extracts the n-grams, :func:`~generativeaikit.tokens.systems.fasttext.fnv1a` hashes
them as fastText does, and
:func:`~generativeaikit.tokens.systems.fasttext.train_fasttext` trains a
:class:`~generativeaikit.tokens.systems.fasttext.FastText` model with the shared
negative-sampling trainer. It uses 1500 buckets instead of two million.

*References:* P. Bojanowski, E. Grave, A. Joulin and T. Mikolov, "Enriching
word vectors with subword information", *Transactions of the Association
for Computational Linguistics* 5, 135-146 (2017),
`DOI <https://doi.org/10.1162/tacl_a_00051>`__.

.. minigallery:: ../../examples/tokens/embeddings/plot_08_fasttext.py

2018 -- The unigram language model and subword regularization
-------------------------------------------------------------

A word has many segmentations into subwords, but BPE always picks one.
Taku Kudo modelled a segmentation :math:`\mathbf{x} = (x_1, \dots, x_m)`
as a product of independent piece probabilities, fitted the probabilities
by EM, and pruned a large seed vocabulary to the pieces whose removal
costs the least likelihood. Encoding takes the Viterbi segmentation;
training a translation model on segmentations sampled from

.. math::

   P(\mathbf{x} \mid X) \propto \Big(\prod_{i=1}^{m} p(x_i)\Big)^{\alpha}

acts as data augmentation, the subword regularization of the title.

*Implementation:* :func:`generativeaikit.tokens.systems.unigram.train_unigram` seeds
substrings up to ``max_len`` characters, runs EM by forward-backward over
each word lattice and prunes; the
:class:`~generativeaikit.tokens.systems.unigram.UnigramTokenizer` encodes by Viterbi
and samples exactly from the lattice by forward filtering, backward
sampling. The seed set is all substrings rather than a suffix array.

*References:* T. Kudo, "Subword regularization: improving neural network
translation models with multiple subword candidates", *Proceedings of ACL
2018*, 66-75 (2018), `DOI <https://doi.org/10.18653/v1/P18-1007>`__.

.. minigallery:: ../../examples/tokens/subwords/plot_04_unigram_lm.py

2018 -- SentencePiece
---------------------

Subword tokenizers still relied on language-specific pre-tokenization, and
detokenization had to guess where the spaces went. Taku Kudo and John
Richardson treated the input as a raw stream of characters with the space
replaced by a visible meta symbol, ▁ (U+2581), so a segmentation is
reversible by concatenation alone:

.. math::

   \operatorname{decode}(x_1, \dots, x_m) =
   \operatorname{replace}(x_1 x_2 \cdots x_m,\ ▁ \to \text{space}).

Either BPE or the unigram model can then be trained without knowing the
language, which made SentencePiece the default tokenizer of multilingual
models.

*Implementation:* :func:`generativeaikit.tokens.systems.sentencepiece.train_sentencepiece`
maps spaces to :data:`~generativeaikit.tokens.utils.text.META` and trains either
model on the result with the ``"meta"`` pre-tokenizer. Normalization
(NFKC) and the C++ suffix-array trainer are left out.

*References:* T. Kudo and J. Richardson, "SentencePiece: a simple and
language independent subword tokenizer and detokenizer for neural text
processing", *Proceedings of EMNLP 2018: System Demonstrations*, 66-71
(2018), `DOI <https://doi.org/10.18653/v1/D18-2012>`__.

.. minigallery:: ../../examples/tokens/subwords/plot_05_sentencepiece.py

2019 -- Byte-level BPE
----------------------

A character vocabulary for all of Unicode is huge, and any character
outside it becomes unknown. GPT-2 ran BPE on UTF-8 bytes: the base
vocabulary is the 256 byte values, so every string is encodable and no
token is ever unknown, while merges recover characters and words:

.. math::

   V_0 = \{0, 1, \dots, 255\}, \qquad
   \operatorname{encode}(x) = \operatorname{BPE}(\operatorname{utf8}(x)).

A regular expression splits the text into words, numbers and punctuation
first so that merges do not cross those boundaries.

*Implementation:* :func:`generativeaikit.tokens.systems.bpe.train_byte_bpe` returns
a :class:`~generativeaikit.tokens.systems.bpe.ByteBPETokenizer` and splits with an
ASCII approximation of GPT-2's pattern,
:data:`~generativeaikit.tokens.utils.text.BYTELEVEL_PATTERN`. GPT-2's printable
byte-to-character table is not needed because tokens are kept as bytes.

*References:* A. Radford, J. Wu, R. Child, D. Luan, D. Amodei and
I. Sutskever, "Language models are unsupervised multitask learners",
OpenAI technical report (2019).

.. minigallery:: ../../examples/tokens/subwords/plot_06_byte_level_bpe.py

2020 -- BPE-dropout
-------------------

Subword regularization needed the unigram model; BPE produces one
segmentation per word, so a model never learns how a word decomposes.
Ivan Provilkov, Dmitrii Emelianenko and Elena Voita kept BPE's merges but
skipped each candidate merge with probability :math:`p` at every step of
encoding,

.. math::

   \text{merge } (a, b) \text{ at a position} \quad \text{with probability } 1 - p,

so training sees many segmentations of the same word; at test time
:math:`p = 0` recovers plain BPE, and :math:`p = 1` gives characters.

*Implementation:* the ``dropout`` argument of
:meth:`generativeaikit.tokens.systems.bpe.BPETokenizer.encode` and
:meth:`generativeaikit.tokens.systems.bpe.ByteBPETokenizer.encode` drops merges
with a seeded generator, and every dropped segmentation still decodes to
the input. The example measures segmentation diversity rather than
translation quality.

*References:* I. Provilkov, D. Emelianenko and E. Voita, "BPE-dropout:
simple and effective subword regularization", *Proceedings of ACL 2020*,
1882-1892 (2020), `DOI <https://doi.org/10.18653/v1/2020.acl-main.170>`__.

.. minigallery:: ../../examples/tokens/subwords/plot_07_bpe_dropout.py

2022 -- ByT5 and token-free models
----------------------------------

Subword vocabularies are brittle under typos and unfamiliar scripts, and
they separate the model from the text it reads. Linting Xue and colleagues
trained T5 directly on UTF-8 bytes, with three special ids and 256 byte
ids. Sequences grow by the bytes-per-token factor :math:`r` of the
tokenizer they replace, and self-attention cost grows with its square:

.. math::

   V = 3 + 256, \qquad
   \frac{\operatorname{cost}_{\text{bytes}}}{\operatorname{cost}_{\text{tokens}}}
   \approx r^2.

ByT5 moves capacity into a deeper encoder and was more robust to noise
and better on spelling-sensitive tasks at similar compute.

*Implementation:* :class:`generativeaikit.tokens.systems.bytes.ByteTokenizer`
reproduces ByT5's ids (offset :data:`~generativeaikit.tokens.systems.bytes.BYTE_OFFSET`);
:func:`~generativeaikit.tokens.systems.bytes.bytes_per_token` and
:func:`~generativeaikit.tokens.systems.bytes.changed_tokens` measure the length
cost and typo robustness against byte-level BPE. No model is trained.

*References:* L. Xue, A. Barua, N. Constant, R. Al-Rfou, S. Narang,
M. Kale, A. Roberts and C. Raffel, "ByT5: towards a token-free future with
pre-trained byte-to-byte models", *Transactions of the Association for
Computational Linguistics* 10, 291-306 (2022),
`DOI <https://doi.org/10.1162/tacl_a_00461>`__.

.. minigallery:: ../../examples/tokens/subwords/plot_08_byt5_bytes.py

2024 -- Detecting under-trained glitch tokens
---------------------------------------------

Some tokens made language models fail strangely: asked to repeat
" SolidGoldMagikarp", GPT-3 said something else. Such tokens were merged by
the tokenizer from its training data but almost never appear in the
model's training data, so their embeddings are barely trained. Sander Land
and Max Bartolo detected them from the weights alone: the unembedding rows
of tokens known to be unused share a direction, and other tokens close to
it are candidates,

.. math::

   s_t = \cos\big(u_t - \bar u,\ \bar u_{\text{ref}} - \bar u\big),

which they then verified by prompting the model to repeat each one.

*Implementation:* :func:`generativeaikit.tokens.systems.glitch.train_counts` counts
token use, :func:`~generativeaikit.tokens.systems.glitch.train_bigram_lm` trains a
toy bigram model with weight decay as the stand-in for the language model,
and :func:`~generativeaikit.tokens.systems.glitch.glitch_report` scores tokens by
the unembedding indicator. The glitch tokens are injected into the
tokenizer's data on purpose, and no prompting check is run.

*References:* S. Land and M. Bartolo, "Fishing for Magikarp: automatically
detecting under-trained tokens in large language models", *Proceedings of
EMNLP 2024*, 11631-11646 (2024),
`DOI <https://doi.org/10.18653/v1/2024.emnlp-main.649>`__.

.. minigallery:: ../../examples/tokens/subwords/plot_09_glitch_tokens.py

2024 -- The Byte Latent Transformer
-----------------------------------

Byte models spend the same compute on every byte, predictable or not.
Artidoro Pagnoni and colleagues grouped bytes into patches whose
boundaries a small byte language model places where the next byte is hard
to predict, so compute follows information:

.. math::

   \text{start a patch at } t \iff
   H(x_t) = -\sum_{v=0}^{255} p(v \mid x_{<t}) \log_2 p(v \mid x_{<t}) > \theta.

A large latent transformer runs over patches, with light byte-level
encoder and decoder. In FLOP-controlled studies up to 8B parameters, BLT
matched tokenizer-based models and scaled better when patch size and
model size grew together.

*Implementation:* :func:`generativeaikit.tokens.systems.byte_ngram.fit_byte_ngram`
fits a :class:`~generativeaikit.tokens.systems.byte_ngram.ByteNGram` back-off model
in place of BLT's small transformer, and
:func:`~generativeaikit.tokens.systems.byte_ngram.entropy_patches` cuts
:class:`~generativeaikit.tokens.core.base.Patches` by the global or relative rule.
The latent transformer itself is not built.

*References:* A. Pagnoni, R. Pasunuru, P. Rodriguez, J. Nguyen, B. Muller,
M. Li, C. Zhou, L. Yu, J. Weston, L. Zettlemoyer, G. Ghosh, M. Lewis,
A. Holtzman and S. Iyer, "Byte Latent Transformer: patches scale better
than tokens", *Proceedings of ACL 2025* (2025),
`arXiv:2412.09871 <https://arxiv.org/abs/2412.09871>`__.

.. minigallery:: ../../examples/tokens/subwords/plot_10_blt_patches.py
