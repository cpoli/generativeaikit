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

4. Sennrich's subword units: the end-of-word marker
---------------------------------------------------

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

5. Analogies: 3CosMul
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

6. SentencePiece: detokenizing without the meta symbol
------------------------------------------------------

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

7. Byte-level BPE: the cost of other scripts
--------------------------------------------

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

8. ByT5: the price of bytes
---------------------------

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

9. Glitch tokens: ranking by norm
---------------------------------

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

10. The Byte Latent Transformer: global against relative patches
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
