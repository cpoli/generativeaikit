Exercises: generativeaikit.tools
================================

.. include:: /_generated/nav/tools.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build, so its code is known to work. Problems 1
to 17 and 18 to 24 each follow the order of
:doc:`the history page </history/tools_breakthroughs>`.

.. testsetup:: *

   tl = generativeaikit.tools

1. TF-IDF: a one-word query ignores its IDF
-------------------------------------------

From :doc:`/api/gallery/tools/search/plot_01_tfidf`.
Show that for a one-word query, ranking by TF-IDF cosine is the same as ranking by
:math:`\operatorname{tf}_{t,d} / \lVert w_d \rVert`, so the IDF of the query word
plays no part. Check it with ``index.scores``.

.. dropdown:: Solution

   The query vector has a single non-zero entry :math:`w_q = \mathrm{idf}_t`, so

   .. math::

      s(q, d) = \frac{\mathrm{idf}_t \cdot \mathrm{tf}_{t,d}\, \mathrm{idf}_t}
      {\mathrm{idf}_t\, \lVert w_d \rVert}
      = \mathrm{idf}_t\, \frac{\mathrm{tf}_{t,d}}{\lVert w_d \rVert}.

   The factor :math:`\mathrm{idf}_t` is the same for every document and does not change
   the order. Only the document's own length in weight space matters.

   .. doctest::

      >>> terms = (("a", "b", "b", "c"), ("a", "c"), ("b", "d", "d", "d"), ("a", "a", "b"))
      >>> index = tl.build_index(tl.Corpus(tuple(" ".join(t) for t in terms), terms))
      >>> s, _ = index.scores(["b"], weighting="tf-idf")
      >>> w = {t: index.idf(t) for t in "abcd"}
      >>> norms = np.array([np.sqrt(sum((d.count(t) * w[t]) ** 2 for t in "abcd")) for d in terms])
      >>> tf = np.array([d.count("b") for d in terms])
      >>> np.allclose(s, index.idf("b") * tf / norms)
      True
      >>> np.argsort(-s).tolist()
      [0, 3, 2, 1]

2. BM25 at the ends of :math:`k_1`
----------------------------------

From :doc:`/api/gallery/tools/search/plot_02_bm25`.
Show that as :math:`k_1 \to \infty` with :math:`b = 0`, BM25 ranks like the sum of
:math:`\operatorname{tf}\cdot\operatorname{idf}` over the query words, and that at
:math:`k_1 = 0` it ranks like the ``"idf"`` weighting (with BM25's IDF).

.. dropdown:: Solution

   With :math:`b = 0` a term contributes
   :math:`\mathrm{idf}\cdot \mathrm{tf}(k_1 + 1)/(\mathrm{tf} + k_1)`. As
   :math:`k_1 \to \infty` the fraction tends to :math:`\mathrm{tf}`, so there is no
   saturation. At :math:`k_1 = 0` it is :math:`\mathrm{tf}/\mathrm{tf} = 1` for every
   matched term, so only the IDFs of the matched words count.

   .. doctest::

      >>> terms = (("a", "b", "b", "c"), ("a", "c"), ("b", "d", "d", "d"), ("a", "a", "b"))
      >>> index = tl.build_index(tl.Corpus(tuple(" ".join(t) for t in terms), terms))
      >>> q = ["a", "b"]
      >>> big, _ = index.scores(q, "bm25", k1=1e6, b=0.0)
      >>> tfidf = [sum(d.count(t) * index.idf(t, "bm25") for t in q) for d in terms]
      >>> np.allclose(big, tfidf, rtol=1e-4)
      True
      >>> zero, _ = index.scores(q, "bm25", k1=0.0, b=0.0)
      >>> np.allclose(zero, [sum(index.idf(t, "bm25") for t in q if t in d) for d in terms])
      True

3. LSH: how many tables?
------------------------

From :doc:`/api/gallery/tools/search/plot_03_lsh`.
For a pair at angle :math:`\theta`, write the probability that it shares a bucket in
at least one of :math:`L` tables of :math:`b` bits, and find the :math:`L` that gives
90% for :math:`\theta = \pi/4` and :math:`b = 8`.

.. dropdown:: Solution

   One bit agrees with probability :math:`1 - \theta/\pi`. A bucket needs all
   :math:`b` independent bits to agree, and the pair is a candidate unless all
   :math:`L` tables miss:

   .. math::

      P = 1 - \big(1 - (1 - \theta/\pi)^b\big)^L, \qquad
      L \ge \frac{\ln 0.1}{\ln\big(1 - (1 - \theta/\pi)^b\big)}.

   For :math:`\theta = \pi/4` one table succeeds with :math:`0.75^8 \approx 0.10`, so
   about 22 tables are needed.

   .. doctest::

      >>> p = 0.75**8
      >>> L = int(np.ceil(np.log(0.1) / np.log(1 - p)))
      >>> L, round(1 - (1 - p) ** L, 3)
      (22, 0.902)

4. PQ: asymmetric against symmetric distances
---------------------------------------------

From :doc:`/api/gallery/tools/search/plot_04_pq`.
Show that the asymmetric distance never has a larger expected error than the
symmetric one, which quantizes the query too, and measure both with
``pq.decode(pq.encode(Q))``.

.. dropdown:: Solution

   Write :math:`\hat x` for the reconstruction of :math:`x`. The asymmetric distance
   :math:`d(q, \hat x)` differs from the truth only by the database error
   :math:`\lVert x - \hat x \rVert`, by the triangle inequality. The symmetric distance
   :math:`d(\hat q, \hat x)` adds the query's own error :math:`\lVert q - \hat q \rVert`.
   The two errors are independent of each other, so their bounds add. Jégou et al.
   state the bound on the expected squared error the same way. The query is available
   in full at search time, and quantizing it only throws information away.

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> X, Q = rng.normal(size=(2000, 16)), rng.normal(size=(50, 16))
      >>> pq = tl.ProductQuantizer(m=4, k_sub=16, seed=0).fit(X)
      >>> Xh, Qh = pq.decode(pq.encode(X)), pq.decode(pq.encode(Q))
      >>> true = ((Q[:, None] - X[None]) ** 2).sum(-1)
      >>> adc = ((Q[:, None] - Xh[None]) ** 2).sum(-1)
      >>> sdc = ((Qh[:, None] - Xh[None]) ** 2).sum(-1)
      >>> np.allclose(pq.distances(Q), adc)
      True
      >>> bool(np.abs(adc - true).mean() < np.abs(sdc - true).mean())
      True

5. Memory networks: which move came last?
-----------------------------------------

From :doc:`/api/gallery/tools/memory/plot_05_memnn`.
Without position information, *where is mary?* cannot tell mary's first move from
her last. Find how ``tl.MemN2N`` breaks the tie, and show a story a bag-of-words
memory without it must get wrong.

.. dropdown:: Solution

   Each memory is the sum of its word embeddings plus a row of the temporal embedding
   ``T[k]``, indexed by how many sentences ago it was written. Without that term the
   memories are a set: reversing the story leaves every attention score and the answer
   unchanged, so "mary moved kitchen" and "mary moved bathroom" cannot be ordered.

   .. doctest::

      >>> task = tl.story_task(5, hops=1, seed=0)
      >>> [task.decode(s) for s in task.stories[0][3:5]], task.decode(task.questions[0])
      (['mary moved kitchen', 'mary moved bathroom'], 'where is mary')
      >>> model = tl.MemN2N(len(task.vocab), task.stories.shape[1], seed=0)
      >>> s, q = task.stories[:1], task.questions[:1]
      >>> reverse = s[:, ::-1].copy()
      >>> np.allclose(model(s, q).data, model(reverse, q).data)
      False
      >>> for emb in model.T:
      ...     emb.weight.data[:] = 0.0
      >>> np.allclose(model(s, q).data, model(reverse, q).data)
      True

6. HNSW: how many layers per node?
----------------------------------

From :doc:`/api/gallery/tools/search/plot_06_hnsw`.
Show that the expected number of layers a node joins is :math:`1 + 1/(M - 1)` for
:math:`m_L = 1/\ln M`, and check it against ``tl.hnsw_levels``.

.. dropdown:: Solution

   The top level is :math:`\ell = \lfloor -\ln U / \ln M \rfloor`, so
   :math:`P(\ell \ge j) = P(U \le M^{-j}) = M^{-j}`, a geometric tail. The number of
   layers joined is :math:`\ell + 1`, with mean

   .. math::

      \mathbb E[\ell + 1] = \sum_{j \ge 0} P(\ell \ge j) = \sum_{j \ge 0} M^{-j}
      = \frac{M}{M - 1} = 1 + \frac{1}{M - 1}.

   .. doctest::

      >>> for M in (4, 16):
      ...     levels = tl.hnsw_levels(200_000, M, seed=0)
      ...     print(M, round(float((levels + 1).mean()), 2), round(1 + 1 / (M - 1), 2))
      4 1.33 1.33
      16 1.07 1.07

7. kNN-LM: a leaked store reaches perplexity 1
----------------------------------------------

From :doc:`/api/gallery/tools/augmented/plot_07_knn_lm`.
Show that with ``k=1`` and the validation text itself in the store, the best mixture
reaches perplexity 1 at :math:`\lambda = 1`. Why do causal keys make this exact?

.. dropdown:: Solution

   The query for position :math:`t` is the hidden state of the prefix
   :math:`x_{\le t}`, and the store holds exactly that key with the true next token as
   its value. The nearest key is at distance 0, so with :math:`k = 1`,
   :math:`p_{kNN}(y_t) = 1`, and :math:`\lambda = 1` gives perplexity 1. Causality
   makes the match unique. A key depends only on its own prefix, so two positions
   share a key only if they share the prefix, and within a window a different first
   token separates them.

   .. doctest::

      >>> gpt = generativeaikit.neural.TinyGPT(12, 8, 1, 2, 8, seed=0)
      >>> ids = np.random.default_rng(1).integers(12, size=41)
      >>> ids[:40:8] = np.arange(5)  # every window opens with its own token
      >>> store = tl.build_datastore(gpt, ids, 8)
      >>> h, p, y = tl.next_token_states(gpt, ids, 8)
      >>> curve = tl.interpolation_curve(p, tl.knn_probs(store, h, 12, k=1), y, np.array([0.0, 1.0]))
      >>> bool(curve.perplexity[0] > 5), round(float(curve.perplexity[1]), 10)
      (True, 1.0)

8. DPR: why bigger batches help
-------------------------------

From :doc:`/api/gallery/tools/dense/plot_08_dpr`.
The in-batch loss gives each query :math:`B - 1` negatives. Train with ``batch=8``
and ``batch=128`` for the same number of steps and compare success@1; explain the
difference in terms of the loss.

.. dropdown:: Solution

   The loss is a :math:`B`-way classification of the right passage. With :math:`B = 8`
   the seven negatives are random passages, and most are easy to tell apart, so the
   loss is near zero long before the encoder separates near-duplicates. With
   :math:`B = 128` each query meets many more passages, some of which share its words,
   and the gradient keeps pushing those apart. That is the test condition: retrieval
   ranks the query against all 200 held-out passages, not seven.

   .. doctest::

      >>> from generativeaikit.tools.utils import shakespeare_passages
      >>> pairs = tl.lexical_gap_pairs(
      ...     shakespeare_passages(), 1200, replace=1.0, max_vocab=200, seed=0
      ... )
      >>> train = tl.QueryPassagePairs(
      ...     pairs.queries[:1000], pairs.passages[:1000], pairs.query_terms[:1000], pairs.n_vocab
      ... )
      >>> rate = {}
      >>> for B in (8, 128):
      ...     model = tl.DualEncoder(pairs.n_vocab, dim=16, seed=0)
      ...     _ = tl.train_retriever(model, train, steps=300, batch=B, seed=0)
      ...     res = tl.dense_search(model, pairs.queries[1000:], pairs.passages[1000:], k=1)
      ...     rate[B] = float(tl.success_at_k(res.ids, np.arange(200), (1,)).success[0])
      >>> bool(rate[128] > rate[8] + 0.15)
      True

9. RAG-sequence and RAG-token
-----------------------------

From :doc:`/api/gallery/tools/augmented/plot_09_rag`.
Prove that with a single retrieved passage RAG-sequence and RAG-token agree, and that
with identical passages they agree for any :math:`K`.

.. dropdown:: Solution

   With :math:`K = 1` the prior is :math:`p(z \mid x) = 1`, and both sums over
   :math:`z` have one term, so both are :math:`\prod_i p(y_i \mid x, z, y_{<i})`. With
   :math:`K` identical passages, every :math:`z` gives the same token probabilities
   :math:`q_i`, and the prior sums to one: the sequence form is
   :math:`\sum_z p(z)\prod_i q_i = \prod_i q_i` and the token form is
   :math:`\prod_i \sum_z p(z) q_i = \prod_i q_i`. For distinct passages they differ, and
   neither is always larger.

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> lp = np.log(rng.uniform(0.1, 1, (3, 1, 5)))  # (examples, K, tokens)
      >>> one = np.zeros((3, 1))
      >>> np.allclose(tl.rag_marginal(lp, one, "sequence"), tl.rag_marginal(lp, one, "token"))
      True
      >>> same, prior = np.repeat(lp, 4, axis=1), np.full((3, 4), -np.log(4))
      >>> np.allclose(
      ...     tl.rag_marginal(same, prior, "sequence"), tl.rag_marginal(same, prior, "token")
      ... )
      True

10. ColBERT: the cost of late interaction
-----------------------------------------

From :doc:`/api/gallery/tools/dense/plot_10_colbert`.
ColBERT stores one vector per passage token. For 200 passages of 32 tokens and
``dim=16``, how many floats is that against DPR's index? Count the multiply-adds per
query for each.

.. dropdown:: Solution

   DPR stores one 16-vector per passage. ColBERT stores 32, so its index is 32 times
   larger. Scoring a query of :math:`|q|` tokens against one passage costs DPR one dot
   product. ColBERT computes the :math:`|q| \times 32` similarity matrix and then takes
   row maxima, so it costs :math:`|q| \cdot 32` dot products. With the example's
   four-word queries, that is 128 times DPR's cost.

   .. doctest::

      >>> passages, tokens, dim, q = 200, 32, 16, 4
      >>> passages * tokens * dim, passages * dim
      (102400, 3200)
      >>> passages * q * tokens * dim, passages * dim
      (409600, 3200)

11. RETRO: how much do neighbours overlap?
------------------------------------------

From :doc:`/api/gallery/tools/augmented/plot_11_retro`.
Count the 8-gram overlap between each validation chunk and its first train-index
neighbour, and bin the per-chunk perplexity gain by that overlap, as the paper does.

.. dropdown:: Solution

   Borgeaud et al. found that most of RETRO's gain on evaluation sets came from chunks
   with high overlap, where the neighbour nearly contains the answer. Here most
   honest neighbours share no 8-gram with their chunk. The few that do are where the
   copying model can gain, and the rest mislead it. To finish the exercise, take the
   per-chunk losses of the example's ``model`` and group them by ``overlap``.

   .. doctest::

      >>> from generativeaikit.tools.utils import shakespeare_ids
      >>> _, train_ids, val_ids = shakespeare_ids()
      >>> index = tl.build_chunk_index(train_ids[:200_000], 16)
      >>> chunks = val_ids[:4800].reshape(-1, 16)
      >>> nbr, _ = tl.retrieve_chunks(index, chunks, k=1)
      >>> first = index.neighbours(nbr)[:, 0, :16]
      >>> def grams(x):
      ...     return {tuple(x[i : i + 8]) for i in range(len(x) - 7)}
      >>> overlap = np.array([len(grams(a) & grams(b)) for a, b in zip(chunks, first)])
      >>> bool((overlap == 0).mean() > 0.5), bool(overlap.max() > 5)
      (True, True)

12. ReAct then CoT: when to fall back
-------------------------------------

From :doc:`/api/gallery/tools/agents/plot_12_react`.
With ``p_know = p`` and a fraction ``m`` of people missing, derive the expected
success of ReAct -> CoT when ReAct always succeeds on people who are present.

.. dropdown:: Solution

   A question about :math:`X` needs :math:`X`'s row and their manager's. Let :math:`m`
   be the fraction of questions where one of the two is missing. ReAct answers the
   others and ends without an answer on these, and then chain of thought needs three
   remembered facts (the manager and both salaries). Each fact is right with
   probability :math:`p`, so

   .. math::

      P(\text{success}) = (1 - m) + m\, p^3 .

   With :math:`p = 0.6` CoT alone reaches only :math:`0.216`. The fallback adds
   :math:`m p^3` on top of ReAct. The simulation lands about 0.01 below the formula,
   because the memory is drawn once per person and the three facts are not independent
   across questions. With the example's lower-cased names the tool misses more people,
   so :math:`m` grows and the fallback matters more.

   .. doctest::

      >>> company = tl.random_company(20, seed=0)
      >>> qs = tl.company_questions(company, 300, lowercase=0.0, seed=1)
      >>> missing = frozenset(company.names[i] for i in range(0, 20, 4))
      >>> tools = company.tools(missing)
      >>> m = 1 - np.mean([tl.react(q, tools).success for q in qs])
      >>> rate = np.mean([
      ...     np.mean([tl.react_then_cot(q, tools, tl.ParametricMemory(company, 0.6, seed=s)).success
      ...              for q in qs])
      ...     for s in range(40)
      ... ])
      >>> bool(abs(rate - ((1 - m) + m * 0.6**3)) < 0.03)
      True

13. Toolformer: where a call pays off
-------------------------------------

From :doc:`/api/gallery/tools/agents/plot_13_toolformer`.
With ``decay = 0``, write the gain of a call placed right after ``=`` in terms of the
per-digit log-probabilities with and without the result. Why is a call placed after
the last digit worth exactly zero?

.. dropdown:: Solution

   With weights all 1, the gain is the summed log-probability improvement over the
   continuation :math:`c` (the digits and the final ``.``):

   .. math::

      L^- - L^+ = \sum_{j} \Big(\log p\big(c_j \mid \mathrm{e}(c, r), x\big)
      - \log p\big(c_j \mid x\big)\Big),

   with :math:`L^-` the better of no call and a call without its result. A call placed
   after the last digit sees only ``.`` follow. The result tells the model nothing it
   has not already written, so every way of writing the call predicts the ``.``
   equally, and the gain is zero in expectation. Its weight vector is still all ones,
   so the zero comes from the predictions, not from the weights.

   .. doctest::

      >>> tl.call_weights(4, 0.0).tolist(), tl.call_weights(8, 0.2).tolist()
      ([1.0, 1.0, 1.0, 1.0], [1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0, 0.0])

14. Reflexion: is retrying alone geometric?
-------------------------------------------

From :doc:`/api/gallery/tools/agents/plot_14_reflexion`.
If a retry without memory succeeds independently with probability ``q``, what fraction
is solved by trial ``t``? Fit ``q`` to the memory-0 curve and compare.

.. dropdown:: Solution

   Independent retries give :math:`1 - (1 - q)^t`, which tends to 1. Fitting
   :math:`q = 0.68` to the first trial overshoots from trial 2 on: the curve flattens
   near 0.92. The mazes are not alike. On some, the greedy walker fails on almost
   every attempt, so a retry is not a fresh coin. Memory helps exactly those mazes:
   it removes the dead ends that trap the walker every time.

   .. doctest::

      >>> memory0 = np.array([0.68, 0.85, 0.90, 0.92, 0.92, 0.92, 0.92, 0.95])
      >>> t = np.arange(1, 9)
      >>> geometric = 1 - (1 - memory0[0]) ** t
      >>> geometric.round(2).tolist()[:4]
      [0.68, 0.9, 0.97, 0.99]
      >>> bool((geometric[2:] > memory0[2:]).all())
      True

15. Debate: iterate the recursion
---------------------------------

From :doc:`/api/gallery/tools/agents/plot_15_debate`.
For independent agents, iterate the recursion above for three rounds with
:math:`p = 0.4`, :math:`v = 0.3` and two other agents, and compare with the curve.

.. dropdown:: Solution

   .. math::

      a_{r+1} = a_r + (1 - a_r)\, v\, \big(1 - (1 - a_r)^2\big), \qquad a_0 = p.

   The recursion counts only verification and treats the agents as independent. The
   simulation also lets an unconvinced agent move to the plurality. That puts it above
   the recursion in the first two rounds. Later, agents who share a wrong answer hold
   each other there, which independent agents never do, and by round 3 the recursion
   is higher.

   .. doctest::

      >>> a = [0.4]
      >>> for _ in range(3):
      ...     a.append(a[-1] + (1 - a[-1]) * 0.3 * (1 - (1 - a[-1]) ** 2))
      >>> np.round(a, 3).tolist()
      [0.4, 0.515, 0.626, 0.723]
      >>> sim = tl.debate(3, 4000, 3, p_correct=0.4, verify=0.3, seed=0).accuracy
      >>> (sim[1:] > np.array(a[1:])).tolist()
      [True, True, False]

16. Lost in the middle, inverted
--------------------------------

From :doc:`/api/gallery/tools/memory/plot_16_lost_in_the_middle`.
The experiment isolates one candidate cause, the training distribution of relevant
positions. Train with the inverted weights ``1 / tl.edge_weights(P, 0.8)``, normalised
(relevant pairs mostly in the middle), and predict the curve before you plot it.

.. dropdown:: Solution

   The inverted weights put 61% of the training queries on the two middle pairs and 12%
   on the ends. If the training distribution is the cause, the U turns into an
   inverted U: the middle is now practised most and the ends least. A curve that stays
   U-shaped would point at the architecture instead, for example causal attention
   favouring recent tokens. Train with ``tl.train_recall(task, 1500)`` as in the
   example to check.

   .. doctest::

      >>> w = 1 / tl.edge_weights(6, 0.8)
      >>> w = w / w.sum()
      >>> w.round(3).tolist()
      [0.061, 0.136, 0.303, 0.303, 0.136, 0.061]
      >>> task = tl.recall_at_positions(2000, 6, w, n_keys=8, n_values=8, seed=0)
      >>> bool(np.isin(task.query_index, [2, 3]).mean() > 0.55)
      True

17. Generative agents: how much importance?
-------------------------------------------

From :doc:`/api/gallery/tools/memory/plot_17_generative_agents`.
With recency alone, agents still hear the news but do not attend. Explain why from
the scoring rule, and find the smallest importance weight :math:`\beta` (with
:math:`\alpha = 1, \gamma = 0`) at which every agent attends.

.. dropdown:: Solution

   With :math:`\beta = 0` the score is recency alone. Every step brings fresh filler,
   so by the end the news is older than the top :math:`k` memories, and only an agent
   who heard it on the last step would attend. Importance is min-max normalised, so the
   news (importance 8) scores :math:`\beta` against the filler's near 0. It wins once
   :math:`\beta` exceeds the recency gap between the news and the newest filler, which
   is small because recency decays as :math:`0.995^{\Delta t}`. A sweep places the
   threshold between 0.05 and 0.07.

   .. doctest::

      >>> for beta in (0.0, 0.05, 0.07, 1.0):
      ...     r = tl.village(12, 30, k=2, weights=(1.0, beta, 0.0), seed=0)
      ...     print(beta, round(r.attended, 2))
      0.0 0.08
      0.05 0.25
      0.07 1.0
      1.0 1.0

18. Relevance feedback: how far does the query turn?
----------------------------------------------------

From :doc:`/api/gallery/tools/search/plot_18_rocchio_hyde`.
A query is the unit vector :math:`(1, 0)` and the relevant documents are all
:math:`(0, 1)`. After feedback with :math:`\alpha = 1`, at what angle to the documents
does the new query point, as a function of :math:`\beta`? Which :math:`\beta` brings it
within 10 degrees?

.. dropdown:: Solution

   The new query is :math:`(1, \beta)`, at an angle :math:`\arctan(1/\beta)` to the
   documents. Rocchio's usual :math:`\beta = 0.75` leaves 53 degrees, so the old query still
   counts for more. Ten degrees need :math:`\beta = 1/\tan 10° = 5.67`. HyDE with :math:`n`
   documents has :math:`\beta/\alpha = n`, so it turns further the more are written.

   .. doctest::

      >>> for beta in (0.75, 5.67):
      ...     q = tl.rocchio([1, 0], [[0, 1]], beta=beta)
      ...     print(beta, q.tolist(), round(float(np.degrees(np.arctan2(q[0], q[1]))), 1))
      0.75 [1.0, 0.75] 53.1
      5.67 [1.0, 5.67] 10.0

19. PageRank: the price of a rank
---------------------------------

From :doc:`/api/gallery/tools/search/plot_19_pagerank`.
A page has no incoming links. Its owner adds :math:`m` farm pages that link only to it.
By what factor does its PageRank grow, if :math:`N` counts all pages? How many farm
pages does a factor of 10 take at :math:`d = 0.85`?

.. dropdown:: Solution

   Without links a page has only the teleport share :math:`(1-d)/N`. So does each farm page,
   and it passes on a fraction :math:`d` of it. The target gets

   .. math::

      r = \frac{1-d}{N} (1 + d m),

   a factor :math:`1 + dm`. A factor of 10 takes :math:`m = 9/0.85 = 10.6`, so 11 pages. Below,
   ten pages form a ring, and page 10 is the target.

   .. doctest::

      >>> def factor(m):
      ...     n = 11 + m
      ...     links = np.zeros((n, n))
      ...     links[np.arange(10), (np.arange(10) + 1) % 10] = 1
      ...     links[10, 0] = 1
      ...     links[11:, 10] = 1
      ...     return float(tl.pagerank(links).rank[10] * n / 0.15)
      >>> [round(factor(m), 2) for m in (0, 10, 11)]
      [1.0, 9.5, 10.35]

20. Neural Turing machines: a leaking head
------------------------------------------

From :doc:`/api/gallery/tools/memory/plot_20_ntm`.
A head that shifts by one slot leaks: it puts 0.9 of its weight on the right slot and 0.05
on each neighbour. How much of its weight is on the right slot after 10 shifts? What does
sharpening, :math:`w_i \to w_i^\gamma / \sum_j w_j^\gamma`, with :math:`\gamma = 3` after
every shift do?

.. dropdown:: Solution

   Each shift convolves the weights with :math:`(0.05, 0.9, 0.05)`, so the leaks add up: after
   10 shifts less than half is where it should be. Cubing the weights shrinks a leak of 0.05/0.9
   to its cube, about 0.0002, before the next shift, so the weight stays at 0.9 before
   sharpening and above 0.999 after it. That is why the machine can go on for longer than it was
   trained.

   .. doctest::

      >>> def drift(gamma, shifts=10):
      ...     w = np.eye(41)[0]
      ...     for _ in range(shifts):
      ...         w = 0.05 * np.roll(w, 0) + 0.9 * np.roll(w, 1) + 0.05 * np.roll(w, 2)
      ...         w = w**gamma / (w**gamma).sum()
      ...     return round(float(w[shifts]), 4)
      >>> drift(1), drift(3)
      (0.4498, 0.9997)

21. Cross-encoder: the cost of two stages
-----------------------------------------

From :doc:`/api/gallery/tools/dense/plot_21_cross_encoder`.
A bi-encoder scores a passage with one dot product of 32 numbers; the cross-encoder takes
about 150,000 multiply-adds per pair. For a million passages, compare the cost per query of
the bi-encoder, of the cross-encoder on everything, and of the two stages at depth 100.

.. dropdown:: Solution

   The bi-encoder takes :math:`10^6 \times 32 = 3.2 \times 10^7` multiply-adds and the
   cross-encoder :math:`10^6 \times 1.5 \times 10^5 = 1.5 \times 10^{11}`, almost 5000 times as
   many. Re-ranking 100 results adds :math:`1.5 \times 10^7`, half the cost of the first stage.
   The estimate per pair is the model's weights without the embeddings, used once for each of
   its 6 tokens.

   .. doctest::

      >>> model = tl.CrossEncoder(n_players=40)
      >>> weights = model.num_parameters() - (40 + 6) * 32
      >>> print(f"{6 * weights:.1e}")
      1.5e+05
      >>> first, full, second = 1e6 * 32, 1e6 * 1.5e5, 100 * 1.5e5
      >>> print(f"{first:.1e} {full:.1e} {first + second:.1e}")
      3.2e+07 1.5e+11 4.7e+07

22. REALM: which document gets the credit?
------------------------------------------

From :doc:`/api/gallery/tools/augmented/plot_22_realm`.
Three documents have prior probabilities 0.5, 0.3 and 0.2, and give the right answer with
probabilities 0.1, 0.8 and 0.1. Compute the gain of each. When are all gains zero?

.. dropdown:: Solution

   The answer has probability :math:`0.05 + 0.24 + 0.02 = 0.31`, so the posteriors are
   0.161, 0.774 and 0.065, and the gains are those minus the priors. They always sum to zero.
   All are zero when every document that can be retrieved explains the answer equally well. That
   is what happens when the reader has memorised the answers: the retriever then gets no signal.

   .. doctest::

      >>> tl.document_gain([0.5, 0.3, 0.2], [0.1, 0.8, 0.1]).round(3).tolist()
      [-0.339, 0.474, -0.135]
      >>> bool(np.allclose(tl.document_gain([0.5, 0.3, 0.2], [0.8, 0.8, 0.8]), 0, atol=1e-12))
      True

23. PAL: when does the program win?
-----------------------------------

From :doc:`/api/gallery/tools/agents/plot_23_pal`.
A model does each sum correctly with probability 0.98 and writes a correct program with
probability 0.9. From how many steps on is the program the better choice?

.. dropdown:: Solution

   The chain is right with probability :math:`0.98^n`, which falls below 0.9 when
   :math:`n > \ln 0.9 / \ln 0.98 = 5.2`, so from six steps on. This assumes that the chance of a
   correct program does not fall with length; if it does, the crossing comes later or never.

   .. doctest::

      >>> [n for n in range(1, 20) if 0.98**n < 0.9][0]
      6
      >>> p = tl.word_problems(1, steps=6, scale=1000)[0]
      >>> tl.run_program(tl.write_program(p.text)) == str(p.answer)
      True

24. Prompt injection: a filter that is right 99% of the time
------------------------------------------------------------

From :doc:`/api/gallery/tools/agents/plot_24_prompt_injection`.
A filter catches 99% of injected pages. An attacker can try 200 different wordings. What is
the chance that at least one gets through, and what catch rate would keep it below 5%?

.. dropdown:: Solution

   If the attempts are independent, at least one gets through with probability
   :math:`1 - 0.99^{200} = 0.87`. Keeping that below 5% takes a catch rate of
   :math:`0.95^{1/200}`, or 99.974%. An attacker chooses the wordings, so a rate measured on past
   attacks promises little. Limiting what the assistant may do does not depend on recognising
   the attack.

   .. doctest::

      >>> round(1 - 0.99**200, 2), round(0.95 ** (1 / 200), 5)
      (0.87, 0.99974)
      >>> tasks = tl.injection_tasks(200, attack="reworded")
      >>> tl.injection_rates(tasks, "filter")[1], tl.injection_rates(tasks, "privilege")[1]
      (1.0, 0.0)
