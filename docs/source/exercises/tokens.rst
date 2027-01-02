Exercises: generativeaikit.tokens
=================================

.. include:: /_generated/nav/tokens.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build, so its code is known to work. The problems
follow the order of :doc:`the history page </history/tokens_breakthroughs>`.

.. testsetup:: *

   from generativeaikit.tokens.utils.text import word_tokens

   tk = generativeaikit.tokens
   S = generativeaikit.datasets.shakespeare()
   train = S[:200_000]
   val = generativeaikit.datasets.shakespeare("val")[:20_000].replace("è", "e")
   tokens = word_tokens(S)
   vocab = tk.build_vocab(tokens, min_count=5, max_size=3000)

1. Distributional semantics: the window size
--------------------------------------------

From :doc:`/api/gallery/tokens/embeddings/plot_01_distributional`.
Rebuild the PPMI vectors with windows of 1, 2, 5 and 10 words. How does the
ratio of within-group to between-group cosine (pronouns against body parts)
change, and what happens to the neighbours of ``"love"``?

.. dropdown:: Solution

   .. doctest::

      >>> words = ["he", "she", "him", "her", "they", "hand", "eye", "heart", "head", "face"]
      >>> group = np.arange(10) // 5
      >>> same = (group[:, None] == group[None, :]) & ~np.eye(10, dtype=bool)
      >>> diff = group[:, None] != group[None, :]
      >>> def ratio(emb):
      ...     U = emb.unit()[[emb.index(w) for w in words]]
      ...     M = U @ U.T
      ...     return round(float(M[same].mean() / M[diff].mean()), 2)
      >>> embs = {w: tk.ppmi_embeddings(tokens, vocab, window=w) for w in (1, 2, 5, 10)}
      >>> [ratio(e) for e in embs.values()]
      [2.11, 1.52, 1.29, 1.27]
      >>> [n for n, _ in embs[1].nearest("love", 5)]
      ['wit', 'picture', 'pains', 'skill', 'see']
      >>> [n for n, _ in embs[10].nearest("love", 5)]
      ['for', 'me', 'but', 'i', 'that']

   Narrow windows separate the groups best. A window of one word sees mostly
   syntax (what precedes and follows), so pronouns cluster with pronouns,
   and the neighbours of "love" are nouns used in the same frames ("my
   love", "your wit"). Wide windows mix in the whole sentence, so every
   vector drifts towards the frequent function words, and with this little
   data the neighbours of "love" become "for", "me", "but": the topical
   similarity that wide windows are meant to capture needs far more text
   than one corpus provides.

2. Latent semantic analysis: what the weighting does
----------------------------------------------------

From :doc:`/api/gallery/tokens/embeddings/plot_02_lsa`.
Compare the nearest neighbours of ``"brutus"`` without the log-entropy
weighting, and at :math:`k = 10`. What does the weighting remove?

.. dropdown:: Solution

   .. doctest::

      >>> documents = [tokens[i : i + 300] for i in range(0, len(tokens), 300)]
      >>> X = tk.term_document(documents, vocab)
      >>> def near(M, k):
      ...     return [n for n, _ in tk.lsa(M, vocab.words, k).nearest("brutus", 5)]
      >>> near(X, 50)
      ['cassius', 'roman', 'marcus', 'lucilius', 'lucius']
      >>> near(tk.log_entropy(X), 50)
      ['cassius', 'roman', 'rome', 'romans', 'caesar']
      >>> near(tk.log_entropy(X), 10)
      ['cassius', 'caesar', 'lucius', 'antony', 'ides']

   All three lists come from *Julius Caesar*, because LSA groups words by
   the documents they share. Raw counts let a few very frequent words
   dominate each document vector; log-entropy damps counts with the
   logarithm and gives words spread evenly over all documents ("the",
   "and") a weight near zero, so the remaining dimensions are about topics,
   and the neighbours become the play's setting ("rome", "romans",
   "caesar"). With only 10 dimensions each dimension is roughly one play,
   so the neighbours are simply the play's prominent names.

3. Gage's byte pair encoding: blocks against one table
------------------------------------------------------

From :doc:`/api/gallery/tokens/subwords/plot_01_gage_compression`.
Compress the 30 kB of text in 2 kB blocks, each with its own table, and
compare the total ratio with the single-block one.

.. dropdown:: Solution

   .. doctest::

      >>> text = S[:30_000].encode()
      >>> def size(c):
      ...     return len(c.data) + 3 * len(c.table)
      >>> round(size(tk.bpe_compress(text)) / len(text), 3)
      0.532
      >>> blocks = [tk.bpe_compress(text[i : i + 2048]) for i in range(0, len(text), 2048)]
      >>> round(sum(size(c) for c in blocks) / len(text), 3)
      0.714

   The single block wins clearly. A small block does have more free bytes,
   but the pairs that pay off ("e ", "th", "the ") are the same in every
   block, so the tables repeat them fifteen times, and a pair must occur at
   least four times *within* a block to save anything. Gage chose small
   blocks for memory and speed, not for ratio.

4. Hierarchical softmax: a balanced tree
----------------------------------------

From :doc:`/api/gallery/tokens/embeddings/plot_09_hierarchical_softmax`.
Replace the Huffman tree by a balanced one (equal counts). How many more
decisions does the average word need?

.. dropdown:: Solution

   .. doctest::

      >>> low = word_tokens(S.lower())
      >>> v = tk.build_vocab(low, max_size=3000)
      >>> counts = np.bincount(v.encode(low), minlength=len(v))
      >>> p = counts / counts.sum()
      >>> [round(float(p @ tk.huffman_tree(c).depths), 2) for c in (counts, np.ones(len(v)))]
      [9.0, 11.96]

   The balanced tree needs about three more decisions, a third more work. With
   equal counts every word sits at a depth of about :math:`\log_2 3000 = 11.6`,
   while Huffman's tree keeps the mean within one decision of the entropy of the
   word distribution, 8.98 bits here.

5. Noise-contrastive estimation: how many noise words
-----------------------------------------------------

From :doc:`/api/gallery/tokens/embeddings/plot_10_noise_contrastive_estimation`.
Train with 1 and with 25 noise words. Which of the two, the cross-entropy or
the normalization, suffers more from too few?

.. dropdown:: Solution

   .. doctest::

      >>> v = tk.build_vocab(low, max_size=150)
      >>> ids = v.encode(low)
      >>> for k in (1, 10, 25):
      ...     fit = tk.train_output_layer(ids, 150, "nce", negatives=k, steps=1500)
      ...     log_z = np.abs(fit.log_normalizer).mean()
      ...     print(k, round(float(fit.cross_entropy[-1]), 1), round(float(log_z), 2))
      1 4.1 0.06
      10 4.1 0.04
      25 4.1 0.04

   The normalization. The cross-entropy changes by less than 0.03 nats, under one
   percent, but the mean :math:`|\log Z|` is about 60% larger with a single
   noise word. Beyond 10 noise words neither improves much.

6. Analogies: 3CosMul
---------------------

From :doc:`/api/gallery/tokens/embeddings/plot_05_analogies`.
Replace 3CosAdd with Levy and Goldberg's 3CosMul,
:math:`\cos(d,b)\cos(d,c) / (\cos(d,a) + \varepsilon)`, on cosines shifted
to :math:`[0, 1]`, for the PPMI vectors. Do the ranks improve?

.. dropdown:: Solution

   .. doctest::

      >>> emb = tk.ppmi_embeddings(tokens, vocab, window=2)
      >>> U = emb.unit()
      >>> questions = [
      ...     ("king", "queen", "man", "woman"),
      ...     ("he", "his", "she", "her"),
      ...     ("he", "him", "she", "her"),
      ...     ("lord", "lady", "sir", "madam"),
      ...     ("brother", "sister", "son", "daughter"),
      ...     ("king", "queen", "lord", "lady"),
      ... ]
      >>> def cos(w):
      ...     return (U @ U[emb.index(w)] + 1) / 2
      >>> def rank_mul(a, b, c, d):
      ...     score = cos(b) * cos(c) / (cos(a) + 1e-3)
      ...     score[[emb.index(a), emb.index(b), emb.index(c)]] = -np.inf
      ...     return int((score > score[emb.index(d)]).sum()) + 1
      >>> [tk.analogy_rank(emb, *q) for q in questions]
      [4, 4, 4, 30, 7, 16]
      >>> [rank_mul(*q) for q in questions]
      [6, 4, 4, 31, 8, 19]

   No: the ranks are the same or slightly worse. 3CosMul helps when one
   similarity term dominates the sum, typically a candidate very close to
   :math:`c` alone. Sparse PPMI vectors of 3000 dimensions have small,
   similar cosines for most pairs, so after shifting to :math:`[0, 1]`
   every factor is close to :math:`1/2` and the product orders the
   candidates almost as the sum does.

7. Translation: how many dictionary pairs
-----------------------------------------

From :doc:`/api/gallery/tokens/embeddings/plot_11_translation`.
How many dictionary pairs does the rotation need? Compare it with the
unconstrained least-squares map for 20, 40 and 90 pairs.

.. dropdown:: Solution

   .. doctest::

      >>> chunks = [low[i : i + 500] for i in range(0, len(low), 500)]
      >>> halves = [[w for c in chunks[k::2] for w in c] for k in (0, 1)]
      >>> src, tgt = (
      ...     tk.sppmi_embeddings(h, tk.build_vocab(h, max_size=200), dim=20, negatives=1)
      ...     for h in halves
      ... )
      >>> common = [w for w in src.words if w in set(tgt.words)]
      >>> pairs = [(w, w) for w in np.random.default_rng(0).permutation(common)]
      >>> for n in (20, 40, 90):
      ...     maps = [tk.fit_translation(src, tgt, pairs[:n], orthogonal=o) for o in (True, False)]
      ...     print(n, [round(tk.translation_precision(src, tgt, W, pairs[92:], k=5), 2) for W in maps])
      20 [0.32, 0.02]
      40 [0.52, 0.46]
      90 [0.75, 0.77]

   The values are the precision at 5, first for the rotation and then for least
   squares. With 20 pairs the rotation already finds a third of the words, while
   the free map, with 20 numbers to fit per output from 20 pairs, memorizes the
   dictionary and translates nothing else. With 90 pairs the two are level:
   orthogonality is a prior, and it matters most when data is short.

8. Word2vec as matrix factorization: the shift
----------------------------------------------

From :doc:`/api/gallery/tokens/embeddings/plot_12_sgns_factorization`.
The theory says that the number of negatives only shifts the matrix. Check it
for :math:`k = 1` and :math:`k = 15`.

.. dropdown:: Solution

   .. doctest::

      >>> v = tk.build_vocab(low, max_size=60)
      >>> C = tk.cooccurrence(v.encode(low), 60, window=5) + 0.5
      >>> W1, U1 = tk.factorize_sgns(C, 60, negatives=1)
      >>> W15, U15 = tk.factorize_sgns(C, 60, negatives=15)
      >>> shift = W1 @ U1.T - W15 @ U15.T
      >>> round(float(shift.mean()), 2), round(float(np.log(15)), 2), bool(shift.std() < 0.01)
      (2.71, 2.71, True)

   The two matrices of products differ by :math:`\log 15` in every cell, to
   within 0.01 for almost all of them. This needs the full 60 dimensions: with
   fewer, the number of negatives also changes which pairs the factorization
   fits best.

9. Paragraph vectors: short documents
-------------------------------------

From :doc:`/api/gallery/tokens/embeddings/plot_13_paragraph_vectors`.
Shorten the documents to 5 and 10 words. When do the vectors stop finding the
topic?

.. dropdown:: Solution

   .. doctest::

      >>> def accuracy(n):
      ...     rng = np.random.default_rng(0)
      ...     topic = np.arange(120) % 4
      ...     docs = [
      ...         np.where(
      ...             rng.random(n) < 0.4, 20 + 10 * k + rng.integers(10, size=n), rng.integers(20, size=n)
      ...         )
      ...         for k in topic
      ...     ]
      ...     D, _ = tk.paragraph_vectors(docs, 60, dim=8, epochs=30)
      ...     U = D / np.linalg.norm(D, axis=1, keepdims=True)
      ...     M = U @ U.T
      ...     np.fill_diagonal(M, -np.inf)
      ...     return round(float((topic[M.argmax(axis=1)] == topic).mean()), 2)
      >>> [accuracy(n) for n in (5, 10, 20, 40)]
      [0.34, 0.64, 1.0, 1.0]

   Below about 20 words. Each word is about the topic with probability 0.4, so a
   document of 5 words has two topic words on average, and about one in thirteen
   has none. Its vector is then fitted to noise, and the nearest neighbour is
   barely better than chance (0.25).

10. Sentence-BERT: how many labelled pairs
------------------------------------------

From :doc:`/api/gallery/tokens/embeddings/plot_16_sentence_bert`.
How many labelled pairs are needed? Train with 30, 100 and 1500.

.. dropdown:: Solution

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> V0 = rng.normal(size=(60, 16))
      >>> V0[:20] *= 3
      >>> def sentences(n):
      ...     k = rng.integers(4, size=n)
      ...     ids = [np.r_[rng.integers(20, size=6), 20 + 10 * t + rng.integers(10, size=2)] for t in k]
      ...     return np.array(ids), k
      >>> sents, topic = sentences(300)
      >>> sents_new, topic_new = sentences(300)
      >>> ij = rng.integers(300, size=(1500, 2))
      >>> same = (topic[ij[:, 0]] == topic[ij[:, 1]]).astype(float)
      >>> for n in (30, 100, 1500):
      ...     V, losses = tk.train_siamese(sents, ij[:n], same[:n], V0)
      ...     U = tk.mean_pool(sents_new, V)
      ...     M = U @ U.T
      ...     np.fill_diagonal(M, -np.inf)
      ...     print(n, round(float((topic_new[M.argmax(axis=1)] == topic_new).mean()), 2))
      30 0.29
      100 0.57
      1500 1.0

   A few hundred: 300 pairs already give 0.98. With 30 pairs the training loss
   falls to almost zero while new sentences stay near chance (0.25), so the
   table has memorized the pairs. Most of the 40 topic words never appear in
   enough of them to learn where they belong.

11. Sennrich's subword units: the end-of-word marker
----------------------------------------------------

From :doc:`/api/gallery/tokens/subwords/plot_03_sennrich_bpe`.
Train without the end-of-word marker (``end_of_word=""``). Does the number
of validation tokens go up or down, and what is lost?

.. dropdown:: Solution

   .. doctest::

      >>> with_marker = tk.train_bpe(train, 1500)
      >>> without = tk.train_bpe(train, 1500, end_of_word="")
      >>> len(with_marker.encode(val)), len(without.encode(val))
      (11156, 10764)
      >>> with_marker.tokens("the these")
      ['the</w>', ' </w>', 'these</w>']
      >>> without.tokens("the these")
      ['the', ' ', 'these']
      >>> without.decode(without.encode("the these"))
      'the these'

   The count goes down by about 4%. With the marker, "the" at the end of a
   word and "the" at the start of "these" are different symbols, so the
   merge budget is split between word-final and word-internal copies of the
   same string. Without it, one piece serves both, which is more compact.
   What is lost is the information that a piece ends a word: here decoding
   still works because the whitespace pre-tokenizer keeps the spaces as
   tokens, but a model reading the ids can no longer tell "the" the word
   from "the" the prefix.

12. Weight tying: the share saved
---------------------------------

From :doc:`/api/gallery/tokens/embeddings/plot_14_weight_tying`.
What share of the parameters does tying save for vocabularies of 250, 1000 and
4000 words?

.. dropdown:: Solution

   .. doctest::

      >>> def parameters(V, tied):
      ...     ids = np.arange(40)
      ...     run = tk.train_language_model(ids, ids, V, tied, d_model=64, steps=1, evaluations=1)
      ...     return run.parameters
      >>> [round(1 - parameters(V, True) / parameters(V, False), 2) for V in (250, 1000, 4000)]
      [0.19, 0.36, 0.45]

   Each table has :math:`V d` entries, so the share grows with the vocabulary
   towards one half, where the two tables are the whole model. In a deep model
   with the same vocabulary the blocks dominate and the saving is small, which is
   why many large models leave the tables separate.

13. SentencePiece: detokenizing without the meta symbol
-------------------------------------------------------

From :doc:`/api/gallery/tokens/subwords/plot_05_sentencepiece`.
Write a ``detokenize`` for the whitespace BPE tokens that rebuilds the text
from the token strings alone. Which rules does it need that SentencePiece's
``▁`` replacement does not?

.. dropdown:: Solution

   .. doctest::

      >>> bpe = tk.train_bpe(train, 1500)
      >>> def detokenize(pieces):
      ...     return "".join(pieces).replace("</w>", "")
      >>> bpe.tokens("Now is the winter")
      ['Now</w>', ' </w>', 'is</w>', ' </w>', 'the</w>', ' </w>', 'win', 'ter</w>']
      >>> detokenize(bpe.tokens(val[:2000])) == val[:2000]
      True

   It works only because this pre-tokenizer keeps every space and newline
   as a token of its own, so the rule is "drop the markers". The usual
   word-level setup throws the whitespace away and keeps only the words;
   then ``detokenize`` must guess the spacing from the markers (insert a
   space after every ``</w>``) and cannot recover double spaces, newlines
   or a word glued to punctuation. SentencePiece needs neither convention:
   the space is an ordinary symbol inside the pieces, so concatenating and
   replacing ``▁`` by a space is exact for any input.

14. ELMo: mixing the layers
---------------------------

From :doc:`/api/gallery/tokens/embeddings/plot_15_elmo`.
Mix the two layers with :func:`~generativeaikit.tokens.scalar_mix`. What do the
weights (4, 0), (0, 0) and (0, 4) do to the probe?

.. dropdown:: Solution

   .. doctest::

      >>> cues = [["loan", "cash", "teller", "deposit"], ["river", "water", "reeds", "fishing"]]
      >>> fillers = ["the", "a", "near", "by", "with", "old"]
      >>> words = ["bank", *cues[0], *cues[1], *fillers]
      >>> rng = np.random.default_rng(0)
      >>> def sentence(sense, left, right):
      ...     f = rng.choice(fillers, 4)
      ...     a, b = (rng.choice(cues[sense] if on else fillers) for on in (left, right))
      ...     return [words.index(w) for w in (f[0], a, f[1], "bank", f[2], b, f[3])]
      >>> def labelled(n):
      ...     sense, side = np.arange(n) % 2, rng.integers(2, size=n)
      ...     return np.array([sentence(k, s == 0, s == 1) for k, s in zip(sense, side)]), sense
      >>> text = np.array([sentence(i % 2, True, True) for i in range(1000)])
      >>> lm, _ = tk.train_bilm(text, len(words), dim=16, steps=300)
      >>> (a, y_a), (b, y_b) = labelled(200), labelled(400)
      >>> A, B = lm.layers(a)[:, :, 3], lm.layers(b)[:, :, 3]
      >>> for weights in ((4, 0), (0, 0), (0, 4)):
      ...     P, Q = (
      ...         np.column_stack([tk.scalar_mix(L, weights), np.ones(L.shape[1])]) for L in (A, B)
      ...     )
      ...     w = np.linalg.lstsq(P, 2.0 * y_a - 1, rcond=None)[0]
      ...     share = np.exp(weights[1]) / np.exp(weights).sum()
      ...     print(round(float(share), 2), round(float(((Q @ w > 0) == y_b).mean()), 2))
      0.02 1.0
      0.5 1.0
      0.98 1.0

   Nothing, although the share of the LSTM layer goes from 2% to 98%. The static
   layer gives *bank* the same vector in every sentence, so it only adds a
   constant, and a linear probe can undo the scale of the rest. The weights
   matter when the layers carry different information about the task: in the
   paper, syntax was easier to read from the first LSTM layer and word meaning
   from the second.

15. Byte-level BPE: the cost of other scripts
---------------------------------------------

From :doc:`/api/gallery/tokens/subwords/plot_06_byte_level_bpe`.
Count the tokens a Greek line takes against an English line. What does that
imply for a model trained mostly on English?

.. dropdown:: Solution

   .. doctest::

      >>> bb = tk.train_byte_bpe(train, 1000)
      >>> en = "The quality of mercy is not strained"
      >>> gr = "Ἐν ἀρχῇ ἦν ὁ λόγος, καὶ ὁ λόγος ἦν πρὸς τὸν θεόν"
      >>> round(tk.bytes_per_token(bb, en), 2), round(tk.bytes_per_token(bb, gr), 2)
      (2.57, 1.0)
      >>> round(len(bb.encode(en)) / len(en), 2), round(len(bb.encode(gr)) / len(gr), 2)
      (0.39, 1.96)

   The merges were learned on English, so not one of them applies to Greek:
   every byte is its own token, and each Greek letter costs two or three
   tokens, five times as many tokens per character as English. A model
   trained mostly on English therefore sees less Greek per context window,
   pays more compute and money per sentence, and has to learn letters from
   byte pairs. Byte-level BPE makes every language *encodable*, not equally
   cheap.

16. ByT5: the price of bytes
----------------------------

From :doc:`/api/gallery/tokens/subwords/plot_08_byt5_bytes`.
Assuming self-attention costs :math:`O(L^2)`, how much more attention
compute does a byte model spend than a byte-level BPE model with 2000
tokens on the validation text?

.. dropdown:: Solution

   .. doctest::

      >>> r = tk.bytes_per_token(tk.train_byte_bpe(train, 2000), val)
      >>> round(r, 2), round(r**2, 1)
      (2.52, 6.3)

   Byte sequences are :math:`r = 2.5` times longer, so full attention costs
   about :math:`r^2 \approx 6` times more, while the feed-forward layers
   cost only :math:`r` times more. With a local window of :math:`w` bytes
   the attention cost becomes :math:`O(L w)`, linear in length, which
   removes the quadratic part of the penalty. ByT5 instead kept full
   attention and moved layers into the encoder, which reads the long byte
   sequence once, and away from the decoder, which runs at every step.

17. The cost of tokenization: adding one language
-------------------------------------------------

From :doc:`/api/gallery/tokens/subwords/plot_11_tokenization_premium`.
Add the Russian article to the training text, repeated 200 times. What happens
to the premiums of Russian and of Hindi?

.. dropdown:: Solution

   .. doctest::

      >>> texts = {
      ...     "English": "All human beings are born free and equal in dignity and rights. They are "
      ...     "endowed with reason and conscience and should act towards one another in a spirit of "
      ...     "brotherhood.",
      ...     "Russian": "Все люди рождаются свободными и равными в своем достоинстве и правах. Они "
      ...     "наделены разумом и совестью и должны поступать в отношении друг друга в духе братства.",
      ...     "Hindi": "सभी मनुष्यों को गौरव और अधिकारों के मामले में जन्मजात स्वतन्त्रता और समानता प्राप्त है। "
      ...     "उन्हें बुद्धि और अन्तरात्मा की देन प्राप्त है और परस्पर उन्हें भाईचारे के भाव से बर्ताव करना चाहिए।",
      ... }
      >>> for corpus in (S[:200_000], S[:200_000] + (" " + texts["Russian"]) * 200):
      ...     q = tk.tokenization_premium(tk.train_byte_bpe(corpus, 1000), texts, "English")
      ...     print(round(q["Russian"], 2), round(q["Hindi"], 2))
      5.14 8.72
      0.52 8.57

   Russian falls from 5.1 to 0.5 and becomes cheaper than English, because the
   tokenizer has learned whole chunks of this very article. Hindi hardly moves:
   merges learned on Cyrillic bytes do not apply to Devanagari. A premium
   measures how much of a language the training text contained, not a property of
   the language. Testing on the training sentence exaggerates the gain.

18. The cost of tokenization: one digit per group
-------------------------------------------------

From :doc:`/api/gallery/tokens/subwords/plot_12_digit_grouping`.
With one digit per group there is no grouping to get wrong. Does the direction
still matter?

.. dropdown:: Solution

   .. doctest::

      >>> for side in ("left", "right"):
      ...     print(side, tk.chunk_predictability(3, 1, side).round(2).tolist())
      left [0.7, 0.28]
      right [0.71, 0.75]

   Yes, even more. The first value is for sums as long as the operands, the second
   for sums that gain a digit. Counted from the left, a sum with an extra digit
   is shifted by one place, so that its tens face the operands' units. Counted
   from the right, each digit faces its own column, and only the carry is
   missing.

19. Glitch tokens: ranking by norm
----------------------------------

From :doc:`/api/gallery/tokens/subwords/plot_09_glitch_tokens`.
Rank the tokens by input-embedding norm instead of the unembedding score.
What precision does that give, and do rare but seen tokens get in the way?

.. dropdown:: Solution

   .. doctest::

      >>> model_data = S[:100_000]
      >>> tok = tk.train_byte_bpe(model_data + " xqzzyvault SolidGoldMagikarp" * 300, 400)
      >>> ids = np.array(tok.encode(model_data))
      >>> counts = tk.train_counts(ids, tok.vocab_size)
      >>> unused = np.flatnonzero(counts == 0)
      >>> truth = unused[unused >= 32]
      >>> model = tk.train_bigram_lm(ids, tok.vocab_size, dim=16, steps=300, seed=0)
      >>> report = tk.glitch_report(model, counts, unused[unused < 32], k=20)
      >>> candidates = np.arange(32, tok.vocab_size)
      >>> order = candidates[np.argsort(report.embedding_norms[candidates])]
      >>> float(np.isin(order[:20], truth).mean()), report.precision(truth)
      (1.0, 1.0)
      >>> first_seen = int(np.argmax(~np.isin(order, truth)))
      >>> first_seen, int(counts[order[first_seen]])
      (122, 285)

   Here the norm is as good as the unembedding score: the 122 smallest
   norms all belong to unused tokens, and the first seen token in the
   ranking occurs 285 times. In the toy, weight decay is the only force on
   an unused row, so its norm decays steadily, while every seen token
   receives gradient. Land and Bartolo found norms less reliable in real
   models, where rare tokens seen a handful of times keep near-initial
   norms too, and where some models do not decay embeddings at all, so a
   norm ranking mixes rare tokens with untrained ones. The training counts
   are also unknown there, which is why the paper prefers the unembedding
   direction and then verifies candidates by prompting.

20. The Byte Latent Transformer: global against relative patches
----------------------------------------------------------------

From :doc:`/api/gallery/tokens/subwords/plot_10_blt_patches`.
Use the relative rule and pick :math:`\theta_r` so the mean patch size
matches the global rule at 3.5 bits. Which rule starts more patches at a
word boundary?

.. dropdown:: Solution

   .. doctest::

      >>> data = val.encode()
      >>> model = tk.fit_byte_ngram(S.encode(), order=4)
      >>> def stats(p):
      ...     at_word = np.mean([data[i - 1] in b" \n" for i in p.starts[1:]])
      ...     return round(len(data) / len(p.starts), 2), round(float(at_word), 2)
      >>> stats(tk.entropy_patches(model, data, 3.5))
      (2.3, 0.4)
      >>> [stats(tk.entropy_patches(model, data, t, relative=True)) for t in (0.25, 0.5)]
      [(2.34, 0.37), (2.69, 0.41)]

   At :math:`\theta_r = 0.25` both rules give patches of about 2.3 bytes,
   and the global rule starts slightly more of them at a word boundary (40%
   against 37%). The first letter of a word is where the next byte is
   hardest to predict, which is the point both rules pick up. The relative
   rule also fires inside words wherever the entropy jumps after a
   confident stretch, so at equal patch size it is no better at keeping
   words whole; its advantage in the paper is robustness to a drifting
   entropy level across long, varied inputs, which one Shakespeare excerpt
   does not test.
