Tool use and agents: breakthroughs
==================================

.. include:: /_generated/nav/tools.rst

.. epigraph::

   "A language model can teach itself to use external tools via simple APIs."
   -- T. Schick et al., *Toolformer*, 2023

A language model stores what it learned in its weights, and it cannot look anything up.
Most of this chapter is about giving it somewhere to look. The first line is
*retrieval*. It began in libraries long before neural networks: relevance feedback in
1971, term weighting in 1972 and BM25 in 1994, then the links of the web, then hashing,
quantization and graphs that make nearest-neighbour search cheap at scale, then learned
re-rankers in 2019 and dense encoders in 2020. The second line puts retrieval *inside* the
model. Neural Turing machines learn to write a memory and read it back, memory networks
attend over stored sentences, kNN-LM mixes a datastore into the next-token distribution,
REALM learns what to retrieve from the prediction loss, RAG marginalises over retrieved
passages and RETRO cross-attends to neighbour chunks. The third line, from 2022, makes
the model an *agent*. It interleaves reasoning with tool calls, writes programs for an
interpreter, teaches itself when a call pays off, learns from its own failures in text,
argues with peers and keeps a memory stream of its own. It also takes orders from the pages
it reads, which is the problem of prompt injection. A coda measures how well a long context is actually used.

This chronology traces the ideas behind :mod:`generativeaikit.tools`, from Rocchio's
relevance feedback in 1971 to generative agents in 2023. Under the scope rule
every tool is simulated in-process: a calculator, a key-value store, a toy database
and a gridworld. The corpus is the bundled Shakespeare, split into speeches, and
model output is never executed. Each entry links to the code and to the gallery
example that reproduces it.

.. contents:: Timeline
   :local:
   :depth: 1

1971 -- Relevance feedback: Rocchio, and later HyDE
---------------------------------------------------

People do not search with the words that documents use. Rocchio had the searcher mark
some of the first results, then moved the query vector towards the average relevant
document and away from the average irrelevant one, so that it picks up the vocabulary of
the collection:

.. math::

   q' = \alpha q + \frac{\beta}{|R|} \sum_{d \in R} d - \frac{\gamma}{|S|} \sum_{d \in S} d

In 2022 HyDE dropped the marks: a language model writes documents that would answer the
query, and their average with the query searches for real ones. In the example, where query
and documents share no word, that lifts the precision of the top ten from 0.05 to 0.88, but only as far as
the simulated writer knows the subject.

*Implementation:* :func:`generativeaikit.tools.systems.feedback.rocchio`,
:func:`generativeaikit.tools.systems.feedback.hyde`,
:func:`generativeaikit.tools.systems.feedback.hypothetical_documents`.
*References:* J. J. Rocchio, "Relevance feedback in information retrieval", in G. Salton (ed.), *The SMART Retrieval System: Experiments in Automatic Document Processing*, Prentice-Hall, 1971, 313-323;
L. Gao, X. Ma, J. Lin, J. Callan, "Precise zero-shot dense retrieval without relevance labels", ACL 2023, `doi:10.18653/v1/2023.acl-long.99 <https://doi.org/10.18653/v1/2023.acl-long.99>`_, `arXiv:2212.10496 <https://arxiv.org/abs/2212.10496>`_.

.. minigallery:: ../../examples/tools/search/plot_18_rocchio_hyde.py

1972 -- TF-IDF: inverse document frequency
------------------------------------------

Spärck Jones argued that a term's value for retrieval falls with the number of
documents it occurs in. A word found everywhere tells you nothing. Weighting term
frequency by that rarity, and ranking by the cosine of the weighted vectors (Salton's
vector space model), gave the baseline that ruled search for two decades:

.. math::

   w_{t,d} = \mathrm{tf}_{t,d} \log\frac{N}{n_t}, \qquad
   s(q, d) = \frac{w_q^\top w_d}{\lVert w_q \rVert \lVert w_d \rVert}.

*Implementation:* :class:`generativeaikit.tools.systems.sparse.InvertedIndex` holds the
postings lists in compressed sparse row form, and
:func:`generativeaikit.tools.systems.sparse.sparse_search` scores with ``weighting="tf-idf"``,
touching only the postings of the query terms. The documents are about 6000 Shakespeare
speeches rather than a library catalogue.
*References:* K. Spärck Jones, "A statistical interpretation of term specificity and
its application in retrieval", *Journal of Documentation* 28, 1972,
`doi:10.1108/eb026526 <https://doi.org/10.1108/eb026526>`_.

.. minigallery:: ../../examples/tools/search/plot_01_tfidf.py

1994 -- BM25: saturation and length normalisation
-------------------------------------------------

Robertson and colleagues derived a ranking function from a probabilistic model of term
occurrence. The second occurrence of a word adds less than the first, and long
documents are discounted. Tuned at TREC as Okapi BM25, it remains the sparse baseline
that dense retrievers are measured against:

.. math::

   s(q, d) = \sum_{t \in q} \mathrm{idf}(t)\,
   \frac{\mathrm{tf}_{t,d} (k_1 + 1)}
   {\mathrm{tf}_{t,d} + k_1 \big(1 - b + b\,|d| / \overline{|d|}\big)}.

*Implementation:* :func:`generativeaikit.tools.systems.sparse.sparse_search` with
``weighting="bm25"`` and Lucene's always-positive IDF. The example compares it with the
coordination, IDF and TF-IDF weightings by success@k.
*References:* S. E. Robertson et al., "Okapi at TREC-3", 1994,
`NIST <https://trec.nist.gov/pubs/trec3/papers/city.ps.gz>`_.

.. minigallery:: ../../examples/tools/search/plot_02_bm25.py

1998 -- PageRank: ranking by links
----------------------------------

Words say what a page is about, not whether to trust it. Brin and Page took each link as
a vote, weighted by the rank of the page that casts it and shared among all its links.
The rank is where a random surfer spends time, following links with probability
:math:`d` and jumping to a random page otherwise:

.. math::

   r_j = \frac{1-d}{N} + d \sum_{i \to j} \frac{r_i}{\deg(i)}

The equation is solved by repeated substitution, which converges at least as fast as
:math:`d^t`. Votes can be bought: in the example, 50 farm pages lift the worst of 200 pages
to second place, and letting the surfer jump only to trusted pages undoes most
of it.

*Implementation:* :func:`generativeaikit.tools.systems.links.pagerank`, :func:`generativeaikit.tools.systems.links.web_graph`.
*References:* S. Brin, L. Page, "The anatomy of a large-scale hypertextual Web search engine", *Computer Networks and ISDN Systems* **30**, 107-117 (1998), `doi:10.1016/S0169-7552(98)00110-X <https://doi.org/10.1016/S0169-7552(98)00110-X>`_.

.. minigallery:: ../../examples/tools/search/plot_19_pagerank.py

1998 -- Locality-sensitive hashing
----------------------------------

Indyk and Motwani made approximate nearest-neighbour search sublinear with hash
functions under which close points collide more often than far ones. Charikar's
random-hyperplane hash (2002) does this for the angle. One bit records which side of a
random hyperplane a vector falls on, :math:`b` bits form a bucket, and :math:`L` tables
give a point several chances to meet its neighbours:

.. math::

   P\big[h(x) = h(y)\big] = 1 - \frac{\theta(x, y)}{\pi}, \qquad
   P[\text{candidate}] = 1 - \Big(1 - \big(1 - \tfrac{\theta}{\pi}\big)^{b}\Big)^{L}.

*Implementation:* :class:`generativeaikit.tools.systems.ann.HyperplaneLSH` hashes 64-dimensional
LSA vectors (:func:`generativeaikit.tools.systems.sparse.lsa`) and re-ranks the candidates
exactly. Recall is measured against :func:`generativeaikit.tools.systems.ann.exact_search`.
*References:* P. Indyk and R. Motwani, "Approximate nearest neighbors: towards removing
the curse of dimensionality", STOC 1998,
`doi:10.1145/276698.276876 <https://doi.org/10.1145/276698.276876>`_; M. Charikar,
"Similarity estimation techniques from rounding algorithms", STOC 2002,
`doi:10.1145/509907.509965 <https://doi.org/10.1145/509907.509965>`_.

.. minigallery:: ../../examples/tools/search/plot_03_lsh.py

2011 -- Product quantization
----------------------------

Jégou, Douze and Schmid compressed each vector to a few bytes. They split it into
:math:`m` blocks, run k-means in each block, and store only the centroid indices. A
query's distance to every stored vector is then a sum of :math:`m` table look-ups. The
asymmetric version keeps the query exact:

.. math::

   \lVert q - x \rVert^2 \approx \sum_{j=1}^{m}
   \big\lVert q^{(j)} - c^{(j)}_{i_j(x)} \big\rVert^2 .

*Implementation:* :class:`generativeaikit.tools.systems.ann.ProductQuantizer`, with codebooks
from :func:`generativeaikit.tools.systems.ann.kmeans`. The example compares recall against
bytes per vector on the LSA vectors.
*References:* H. Jégou, M. Douze and C. Schmid, "Product quantization for nearest
neighbor search", *IEEE TPAMI* 33, 2011,
`doi:10.1109/TPAMI.2010.57 <https://doi.org/10.1109/TPAMI.2010.57>`_.

.. minigallery:: ../../examples/tools/search/plot_04_pq.py

2014 -- Neural Turing machines
------------------------------

A recurrent network keeps everything it remembers in one fixed-size state. Graves, Wayne and
Danihelka gave the network a separate memory :math:`M` and heads that read and write it.
Each head spreads a weight :math:`w` over all slots, by content or by moving on from its
last position, so the whole machine can be trained by gradient descent:

.. math::

   r = \sum_i w_i M_i, \qquad M_i \leftarrow M_i (1 - w_i e) + w_i a

Trained to copy sequences of up to 6 vectors, the example's machine copies 14 without
error by writing them to consecutive slots and reading those back. An LSTM with nine
times the parameters is near chance at that length. Reading by content became the attention
of memory networks and transformers.

*Implementation:* :class:`generativeaikit.tools.systems.ntm.NeuralTuringMachine`,
:class:`generativeaikit.tools.systems.ntm.LSTMCopier`, :func:`generativeaikit.tools.systems.ntm.train_copy`.
*References:* A. Graves, G. Wayne, I. Danihelka, "Neural Turing machines", 2014, `arXiv:1410.5401 <https://arxiv.org/abs/1410.5401>`_.

.. minigallery:: ../../examples/tools/memory/plot_20_ntm.py

2015 -- Memory networks
-----------------------

Weston, Chopra and Bordes gave a network an explicit memory of sentences, and
Sukhbaatar et al. made reading it a soft attention trained end to end. Each *hop*
attends over the memories and adds the result to the question state, so a question
that needs two facts takes two hops:

.. math::

   p_i = \operatorname{softmax}_i\big((u^k)^\top m_i\big), \qquad
   u^{k+1} = u^k + \sum_i p_i\, c_i .

*Implementation:* :class:`generativeaikit.tools.systems.memnet.MemN2N`, with adjacent weight
tying and a learned temporal encoding, trained by
:func:`generativeaikit.tools.systems.memnet.train_memn2n`. The stories come from
:func:`generativeaikit.tools.systems.memnet.story_task`, a seeded rebuild of bAbI tasks 1 and 2.
*References:* J. Weston, S. Chopra and A. Bordes, "Memory networks",
`arXiv:1410.3916 <https://arxiv.org/abs/1410.3916>`_; S. Sukhbaatar et al.,
"End-to-end memory networks", NeurIPS 2015,
`arXiv:1503.08895 <https://arxiv.org/abs/1503.08895>`_.

.. minigallery:: ../../examples/tools/memory/plot_05_memnn.py

2016 -- HNSW: navigable small-world graphs
------------------------------------------

Malkov and Yashunin built a hierarchy of proximity graphs. Each element joins the
layers up to a random top level, a greedy search starts in the sparse upper layers,
and it descends to the dense bottom layer. The search touches a logarithmic number of
nodes, and HNSW became the default index of vector databases:

.. math::

   \ell = \big\lfloor -\ln U \cdot m_L \big\rfloor, \quad U \sim \mathcal U(0, 1),
   \qquad m_L = 1 / \ln M .

*Implementation:* :class:`generativeaikit.tools.systems.ann.HNSW`, with the simple
neighbour selection (the paper's Algorithm 3, not the heuristic) and a search beam ``ef``. The levels come from
:func:`generativeaikit.tools.systems.ann.hnsw_levels`. Thousands of vectors stand in for
billions.
*References:* Y. A. Malkov and D. A. Yashunin, "Efficient and robust approximate
nearest neighbor search using hierarchical navigable small world graphs",
`arXiv:1603.09320 <https://arxiv.org/abs/1603.09320>`_.

.. minigallery:: ../../examples/tools/search/plot_06_hnsw.py

2019 -- Cross-encoder re-ranking
--------------------------------

A search engine that embeds query and passage separately, or counts their words, never
compares the two directly. Nogueira and Cho gave BERT both as one sequence and trained it to
output a relevance score:

.. math::

   s(q, p) = w^\top\, \mathrm{BERT}([q; p])

It costs a full pass per pair, so it only re-orders the top results of a cheap first
search, which sets the ceiling. In the example, reports contain the same words in a
different order: BM25 puts the right one first for 18% of the queries, and re-ranking its
top eight for 99%.

*Implementation:* :class:`generativeaikit.tools.systems.cross_encoder.CrossEncoder`,
:func:`generativeaikit.tools.systems.cross_encoder.train_cross_encoder`,
:func:`generativeaikit.tools.systems.cross_encoder.rerank`.
*References:* R. Nogueira, K. Cho, "Passage re-ranking with BERT", 2019, `arXiv:1901.04085 <https://arxiv.org/abs/1901.04085>`_.

.. minigallery:: ../../examples/tools/dense/plot_21_cross_encoder.py

2020 -- kNN-LM: a datastore for the next token
----------------------------------------------

Khandelwal et al. kept a trained language model frozen and stored a pair (hidden
state, next token) for every position of a text. At test time the nearest keys vote for
the next token, and their vote is mixed with the model's own distribution. Nothing is
retrained, so memorising more text means adding rows to the store:

.. math::

   p(y \mid x) = (1 - \lambda)\, p_{LM}(y \mid x)
   + \lambda \sum_{(k_i, v_i) \in \mathcal N(x)} [v_i = y]\,
   \frac{e^{-\lVert h(x) - k_i \rVert^2 / T}}{\sum_j e^{-\lVert h(x) - k_j \rVert^2 / T}} .

*Implementation:* :func:`generativeaikit.tools.systems.retrieval_lm.build_datastore`,
:func:`generativeaikit.tools.systems.retrieval_lm.knn_probs` and
:func:`generativeaikit.tools.systems.retrieval_lm.interpolation_curve`. They sit next to a
30k-parameter character TinyGPT, whose perplexity is measured on
``shakespeare("val")``. The store has 64k keys rather than 103M.
*References:* U. Khandelwal et al., "Generalization through memorization: nearest
neighbor language models", ICLR 2020,
`arXiv:1911.00172 <https://arxiv.org/abs/1911.00172>`_.

.. minigallery:: ../../examples/tools/augmented/plot_07_knn_lm.py

2020 -- REALM: retrieval learned from the prediction loss
---------------------------------------------------------

Nobody labels which passage helps a language model fill in a word. REALM treats the
retrieved document :math:`z` as a hidden variable and maximises the probability of the
answer summed over documents. The gradient on a retrieval score :math:`s_z` is then the
credit the document earned beyond what was expected of it:

.. math::

   p(y \mid x) = \sum_z p(z \mid x)\, p(y \mid x, z)

   \frac{\partial \log p(y \mid x)}{\partial s_z} = p(z \mid x, y) - p(z \mid x)

The example shows when this works. If the documents never change, the reader memorises the
answers and the retriever learns nothing. If their contents change during training, the
retriever learns to find the right one, for keys it was never trained on too.

*Implementation:* :class:`generativeaikit.tools.systems.realm.RealmModel`, :func:`generativeaikit.tools.systems.realm.document_gain`,
:func:`generativeaikit.tools.systems.realm.train_realm`.
*References:* K. Guu, K. Lee, Z. Tung, P. Pasupat, M.-W. Chang, "Retrieval augmented language model pre-training", ICML 2020, PMLR 119, 3929-3938, `arXiv:2002.08909 <https://arxiv.org/abs/2002.08909>`_.

.. minigallery:: ../../examples/tools/augmented/plot_22_realm.py

2020 -- DPR: dense passage retrieval
------------------------------------

Karpukhin et al. replaced sparse term matching with two encoders trained so that a
question's vector lands near its passage's. Every other passage in the batch serves as
a free negative. Dense vectors bridge the *lexical gap*: a query and its passage need
not share a word:

.. math::

   \mathcal L = -\log \frac{e^{E_Q(q)^\top E_P(p^+)}}
   {e^{E_Q(q)^\top E_P(p^+)} + \sum_{p^-} e^{E_Q(q)^\top E_P(p^-)}} .

*Implementation:* :class:`generativeaikit.tools.systems.dense.DualEncoder` (mean-pooled
embeddings, without BERT) and :func:`generativeaikit.tools.systems.dense.in_batch_loss`. They
are trained on :func:`generativeaikit.tools.systems.dense.lexical_gap_pairs`, synthetic
query-passage pairs whose words are partly swapped for synonyms.
*References:* V. Karpukhin et al., "Dense passage retrieval for open-domain question
answering", EMNLP 2020, `arXiv:2004.04906 <https://arxiv.org/abs/2004.04906>`_.

.. minigallery:: ../../examples/tools/dense/plot_08_dpr.py

2020 -- RAG: retrieval-augmented generation
-------------------------------------------

Lewis et al. treated the retrieved passage as a latent variable and marginalised it
out. *RAG-sequence* uses one passage for the whole answer. *RAG-token* lets each token
draw on a different passage:

.. math::

   p_{\text{seq}}(y \mid x) = \sum_z p(z \mid x) \prod_i p(y_i \mid x, z, y_{<i}),
   \qquad
   p_{\text{tok}}(y \mid x) = \prod_i \sum_z p(z \mid x)\, p(y_i \mid x, z, y_{<i}).

*Implementation:* :func:`generativeaikit.tools.systems.retrieval_lm.rag_marginal`, with
:func:`generativeaikit.tools.systems.retrieval_lm.rag_inputs` and
:func:`generativeaikit.tools.systems.retrieval_lm.train_masked_lm` for a character TinyGPT
reading retrieved 32-character Shakespeare chunks. The retriever is
:func:`generativeaikit.tools.systems.retrieval_lm.retrieve_chunks` over hashed n-gram embeddings and
stays frozen; the paper trains its query encoder.
*References:* P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive
NLP tasks", NeurIPS 2020, `arXiv:2005.11401 <https://arxiv.org/abs/2005.11401>`_.

.. minigallery:: ../../examples/tools/augmented/plot_09_rag.py

2020 -- ColBERT: late interaction
---------------------------------

Khattab and Zaharia kept one vector per token instead of pooling each passage into
one. A query token scores its best match among the passage's tokens, so an exact word
match stays a sharp signal. Passage vectors are still computed offline:

.. math::

   s(q, p) = \sum_{i \in q} \max_{j \in p} E(q_i)^\top E(p_j) .

*Implementation:* :class:`generativeaikit.tools.systems.dense.ColBERT`, trained with the same
in-batch loss and budget as the dual encoder, and searched by
:func:`generativeaikit.tools.systems.dense.dense_search`.
*References:* O. Khattab and M. Zaharia, "ColBERT: efficient and effective passage
search via contextualized late interaction over BERT", SIGIR 2020,
`arXiv:2004.12832 <https://arxiv.org/abs/2004.12832>`_.

.. minigallery:: ../../examples/tools/dense/plot_10_colbert.py

2021 -- RETRO: chunked cross-attention
--------------------------------------

Borgeaud et al. split the input into chunks and retrieved neighbours for each one from
a trillion-token database. The decoder cross-attends only to the neighbours of the
*previous* chunk, which keeps it causal. The paper's own caution is leakage: much of
the gain comes from neighbours that overlap the evaluation text:

.. math::

   \mathrm{CCA}(H_u, E_{u-1}) = \operatorname{softmax}\!\Big(
   \frac{H_u W_Q (E_{u-1} W_K)^\top}{\sqrt d}\Big) E_{u-1} W_V .

*Implementation:* :class:`generativeaikit.tools.systems.retrieval_lm.RETRO` and
:class:`generativeaikit.tools.systems.retrieval_lm.ChunkedCrossAttention`. The chunk index is
:func:`generativeaikit.tools.systems.retrieval_lm.build_chunk_index`, which uses hashed n-gram
embeddings in place of frozen BERT. The model has 40k parameters, and the example
compares a train-only index with a leaked one.
*References:* S. Borgeaud et al., "Improving language models by retrieving from
trillions of tokens", ICML 2022, `arXiv:2112.04426 <https://arxiv.org/abs/2112.04426>`_.

.. minigallery:: ../../examples/tools/augmented/plot_11_retro.py

2022 -- ReAct: reasoning and acting
-----------------------------------

Yao et al. prompted a model to interleave a *thought*, an *action* against a tool and
the *observation* it returns. Reasoning plans the next call, and the observations
ground the reasoning, so the model hallucinates less than with chain of thought alone.
When the tools fail, falling back to chain of thought does best:

.. math::

   \tau = (t_1, a_1, o_1, \dots, t_n, a_n, o_n), \qquad
   o_i = \mathrm{tool}(a_i), \quad (t_{i+1}, a_{i+1}) \sim \pi(\cdot \mid q, \tau_{\le i}).

*Implementation:* :func:`generativeaikit.tools.systems.agents.react`,
:func:`generativeaikit.tools.systems.agents.chain_of_thought` and
:func:`generativeaikit.tools.systems.agents.react_then_cot`. They are scripted policies over a
simulated company database (:class:`generativeaikit.tools.systems.environments.ToolBox`), and
:class:`generativeaikit.tools.systems.agents.ParametricMemory` stands in for what an LLM
recalls.
*References:* S. Yao et al., "ReAct: synergizing reasoning and acting in language
models", ICLR 2023, `arXiv:2210.03629 <https://arxiv.org/abs/2210.03629>`_.

.. minigallery:: ../../examples/tools/agents/plot_12_react.py

2022 -- PAL: program-aided language models
------------------------------------------

Chain-of-thought prompting makes a model write out its steps, and then it gets the
arithmetic wrong. In PAL the steps are lines of a program, and an interpreter computes the
result. A chain of :math:`n` sums done in the model's head, each right with probability
:math:`p`, is right with probability about

.. math::

   p^{\,n}

while the program is exact if it is the right program. In the example, a small transformer
that adds correctly 99% of the time falls to 87% over eight steps and to zero for numbers
ten times larger than in its training. The programs there come from a script, so writing
them never fails, and a small interpreter of assignments runs them, not Python.

*Implementation:* :func:`generativeaikit.tools.systems.pal.write_program`, :func:`generativeaikit.tools.systems.pal.run_program`,
:func:`generativeaikit.tools.systems.pal.mental_arithmetic`.
*References:* L. Gao, A. Madaan, S. Zhou, U. Alon, P. Liu, Y. Yang, J. Callan, G. Neubig, "PAL: program-aided language models", ICML 2023, PMLR 202, 10764-10799, `arXiv:2211.10435 <https://arxiv.org/abs/2211.10435>`_.

.. minigallery:: ../../examples/tools/agents/plot_23_pal.py

2023 -- Toolformer: self-supervised tool calls
----------------------------------------------

Schick et al. let a model annotate its own training text with API calls. A call is kept
only when inserting it and its result lowers the loss of the following tokens by at
least :math:`\tau`. The model is then fine-tuned on the kept calls, and it learns when
a tool pays off:

.. math::

   L^- - L^+ \ge \tau, \qquad
   L^+ = -\sum_j w_{j}\, \log p\big(x_{i+j} \mid \mathrm{e}(c, r), x_{< i+j}\big),
   \quad L^- = \min\big(L(\varepsilon), L(\mathrm{e}(c, \varepsilon))\big).

*Implementation:* :func:`generativeaikit.tools.systems.toolformer.filter_calls`,
:func:`generativeaikit.tools.systems.toolformer.augment` and
:func:`generativeaikit.tools.systems.toolformer.generate_with_tool`. A 27k-parameter character
TinyGPT learns three-digit addition with a calculator. Candidate positions are
enumerated rather than sampled from the model.
*References:* T. Schick et al., "Toolformer: language models can teach themselves to
use tools", NeurIPS 2023, `arXiv:2302.04761 <https://arxiv.org/abs/2302.04761>`_.

.. minigallery:: ../../examples/tools/agents/plot_13_toolformer.py

2023 -- Prompt injection
------------------------

An agent that reads web pages takes in text written by strangers. Greshake and colleagues
showed that instructions hidden in such text can take over the applications built on
language models, because the user's request and the retrieved page reach the model as one
sequence:

.. math::

   \text{context} = [\text{user's request};\ \text{page}]

The example runs a simulated assistant that obeys every order it reads. A filter for known
phrases stops the attack it knows and none of the reworded ones. Allowing mail only to
addresses the user gave stops both, and costs the tasks that needed an address from the
page. No defence is known that is both general and free.

*Implementation:* :func:`generativeaikit.tools.systems.injection.injection_tasks`,
:func:`generativeaikit.tools.systems.injection.run_assistant`, :func:`generativeaikit.tools.systems.injection.injection_rates`.
*References:* K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, M. Fritz, "Not what you've signed up for: compromising real-world LLM-integrated applications with indirect prompt injection", AISec 2023, 79-90, `doi:10.1145/3605764.3623985 <https://doi.org/10.1145/3605764.3623985>`_, `arXiv:2302.12173 <https://arxiv.org/abs/2302.12173>`_.

.. minigallery:: ../../examples/tools/agents/plot_24_prompt_injection.py

2023 -- Reflexion: verbal reinforcement
---------------------------------------

Shinn et al. had an agent that failed a task write a short reflection on why, and
prepended its last few reflections to the next attempt. No weights change, because the
memory is text, yet success rises over trials:

.. math::

   \tau_{t+1} \sim \pi(\cdot \mid \text{task}, \mathrm{mem}_t), \qquad
   \mathrm{mem}_{t+1} = \big(\mathrm{mem}_t + [\mathrm{reflect}(\tau_t)]\big)_{-\Omega:} .

*Implementation:* :func:`generativeaikit.tools.systems.agents.reflexion` on
:class:`generativeaikit.tools.systems.environments.GridWorld` mazes from
:func:`generativeaikit.tools.systems.agents.random_maze`. The policy is a greedy walker, and a
reflection is the list of dead ends it met, written from a template.
*References:* N. Shinn et al., "Reflexion: language agents with verbal reinforcement
learning", NeurIPS 2023, `arXiv:2303.11366 <https://arxiv.org/abs/2303.11366>`_.

.. minigallery:: ../../examples/tools/agents/plot_14_reflexion.py

2023 -- Multi-agent debate
--------------------------

Du et al. had several model instances answer, read each other's answers and revise
over a few rounds, which raised accuracy on arithmetic and factual questions. The gain
needs a correct answer to be recognisable once seen. It shrinks when the agents make
the same mistakes:

.. math::

   a_{r+1} = a_r + (1 - a_r)\, v\, \big(1 - (1 - a_r)^{n-1}\big)
   \quad \text{(independent agents, verification only)} .

*Implementation:* :func:`generativeaikit.tools.systems.agents.debate` simulates the agents as
answer distributions: a correct-answer probability, a verification probability and a
shared "trap" answer that correlates their errors. No text is generated.
*References:* Y. Du et al., "Improving factuality and reasoning in language models
through multiagent debate", ICML 2024,
`arXiv:2305.14325 <https://arxiv.org/abs/2305.14325>`_.

.. minigallery:: ../../examples/tools/agents/plot_15_debate.py

2023 -- Lost in the middle
--------------------------

Liu et al. moved the relevant document through a long context and found a U-shaped
curve. Models used information at the start and the end of their input far better
than in the middle. The example tests one candidate cause, the training distribution
of relevant positions:

.. math::

   \mathrm{acc}(i) = P\big[\hat y = y \mid \text{relevant item at position } i\big],
   \qquad
   w_i \propto e^{-s \min(i,\, P - 1 - i)} .

*Implementation:* :func:`generativeaikit.tools.systems.context.recall_at_positions`,
:func:`generativeaikit.tools.systems.context.train_recall` and
:func:`generativeaikit.tools.systems.context.position_curve`. A TinyGPT is trained on
associative recall with the queried pair drawn from
:func:`generativeaikit.tools.systems.context.edge_weights`, in place of multi-document question
answering.
*References:* N. F. Liu et al., "Lost in the middle: how language models use long
contexts", *TACL* 12, 2024, `arXiv:2307.03172 <https://arxiv.org/abs/2307.03172>`_.

.. minigallery:: ../../examples/tools/memory/plot_16_lost_in_the_middle.py

2023 -- Generative agents
-------------------------

Park et al. populated a village with agents. Each one keeps a *memory stream* of
observations, retrieves memories by recency, importance and relevance, and writes
reflections when important events pile up. One agent's party invitation spread through
the village by conversation alone:

.. math::

   \mathrm{score}(m) = \alpha\, \mathrm{recency}(m) + \beta\, \mathrm{importance}(m)
   + \gamma\, \mathrm{relevance}(m, q) .

*Implementation:* :class:`generativeaikit.tools.systems.agents.MemoryStream` and
:func:`generativeaikit.tools.systems.agents.village`. Relevance is the cosine of hashed
bag-of-words vectors, and reflections are templates rather than LLM summaries.
*References:* J. S. Park et al., "Generative agents: interactive simulacra of human
behavior", UIST 2023, `arXiv:2304.03442 <https://arxiv.org/abs/2304.03442>`_.

.. minigallery:: ../../examples/tools/memory/plot_17_generative_agents.py
