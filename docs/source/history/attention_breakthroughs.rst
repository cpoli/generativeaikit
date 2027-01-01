Attention and transformers: breakthroughs
=========================================

.. include:: /_generated/nav/attention.rst

.. epigraph::

   "We propose a new simple network architecture, the Transformer, based solely on
   attention mechanisms, dispensing with recurrence and convolutions entirely."
   -- Ashish Vaswani et al., 2017

Attention began as a fix for one bottleneck: an RNN translator had to squeeze a whole
sentence into one state, and in 2014 its decoder was allowed to look back at every
encoder state instead. Three years later the transformer kept only the look-back:
scaled dot products, many heads, and position vectors added to the input, because
attention by itself cannot tell where a token sits. Pointer networks and the first
self-attentive models prepared that step, and the first transformer still paired an
encoder with a decoder.

Most of what followed answers one of two questions. *Where is a token?* Relative
offsets, rotations and linear biases replaced absolute positions, each promising to
carry a model trained on short inputs to longer ones. *What does it cost?* Full
attention compares every pair of tokens and caches every key and value, so sparse
patterns, sliding windows, shared key-value heads, low-rank latents and attention
sinks trade a little quality for memory. The block around attention changed too, mostly so
that deeper and wider models would train: pre-LN, RMSNorm, gated feed-forward layers and
normalized queries and keys, with rank collapse as the reason the residual path matters.

This chronology traces those ideas through :mod:`generativeaikit.attention`. Most variants are
drop-in replacements for :class:`~generativeaikit.neural.CausalSelfAttention` inside one
configurable :class:`~generativeaikit.attention.systems.transformer.TransformerLM`, trained on
:mod:`generativeaikit.neural` with the copy, recall and Shakespeare data of
:mod:`generativeaikit.datasets`. Each entry gives the key equation and links the code and a
gallery example that reproduces the effect at tiny scale.

.. contents:: Timeline
   :local:
   :depth: 1

2014 -- Additive attention
--------------------------

An RNN encoder-decoder squeezes the whole source sentence into its final state, and
its translations degrade with length. Bahdanau, Cho and Bengio let the decoder look
back at every encoder state instead, scoring each with a one-hidden-layer network and
reading a softmax-weighted average, so the alignment between source and target is
learned with the translation:

.. math::

   e_{ij} = v^\top \tanh(W s_{i-1} + U h_j), \qquad
   a_{ij} = \frac{\exp e_{ij}}{\sum_k \exp e_{ik}}, \qquad
   c_i = \sum_j a_{ij} h_j .

*Implementation:* :class:`generativeaikit.attention.systems.classic.AdditiveAttention` inside the GRU
encoder-decoder :class:`~generativeaikit.attention.systems.classic.Seq2SeqAttention`, on sequence reversal instead
of English-French translation; the learned alignment is the anti-diagonal.

*References:* D. Bahdanau, K. Cho and Y. Bengio, "Neural machine translation by jointly
learning to align and translate", *ICLR* (2015),
`arXiv:1409.0473 <https://arxiv.org/abs/1409.0473>`__.

.. minigallery:: ../../examples/attention/foundations/plot_01_additive_attention.py

2015 -- Pointer networks
------------------------

Sorting a list or listing the corners of a convex hull has an answer made of *input
positions*, so its output vocabulary grows with the input. Vinyals, Fortunato and Jaitly
removed the output layer: the additive attention weights are themselves the prediction, and
one set of parameters serves every length:

.. math::

   u^i_j = v^\top \tanh(W_1 e_j + W_2 d_i), \qquad
   p(C_i = j \mid C_1, \dots, C_{i-1}) = \mathrm{softmax}(u^i)_j .

*Implementation:* :class:`generativeaikit.attention.systems.pointer.PointerNetwork`, with GRUs
instead of LSTMs and positions already used masked out. It learns to sort 4 to 8 numbers and
then sorts 20 with 95% of the pointers right; the paper solves convex hulls, Delaunay
triangulations and small travelling-salesman tours.

*References:* O. Vinyals, M. Fortunato and N. Jaitly, "Pointer networks", *NeurIPS* (2015),
`arXiv:1506.03134 <https://arxiv.org/abs/1506.03134>`__.

.. minigallery:: ../../examples/attention/foundations/plot_18_pointer_networks.py

2015 -- Multiplicative attention
--------------------------------

Luong, Pham and Manning simplified the scorer to a product of the current decoder
state with each encoder state, and added a location-only variant that predicts the
alignment from the decoder state alone. The parameter-free dot score is the one the
transformer kept:

.. math::

   \mathrm{score}(h_t, \bar h_s) = h_t^\top \bar h_s, \quad
   h_t^\top W_a \bar h_s \quad\text{or}\quad (W_a h_t)_s, \qquad
   \tilde h_t = \tanh\left(W_c [c_t; h_t]\right).

*Implementation:* :class:`generativeaikit.attention.systems.classic.MultiplicativeAttention` with the
``"dot"``, ``"general"`` and ``"location"`` scores, in the same GRU model and reversal
task as the previous entry.

*References:* M.-T. Luong, H. Pham and C. D. Manning, "Effective approaches to
attention-based neural machine translation", *EMNLP* (2015),
`arXiv:1508.04025 <https://arxiv.org/abs/1508.04025>`__.

.. minigallery:: ../../examples/attention/foundations/plot_02_multiplicative_attention.py

2016 -- Self-attention before the transformer
---------------------------------------------

Within two years attention moved from between two sentences to inside one. Cheng, Dong and
Lapata let an LSTM attend to its own earlier states; Parikh and colleagues dropped the
recurrence and compared two sentences through attention alone, with almost an order of
magnitude fewer parameters than earlier models; Lin and colleagues read a sentence with
:math:`r` attention "hops" and penalized hops that look at the same words:

.. math::

   A = \mathrm{softmax}\bigl(W_{2} \tanh(W_{1} H^\top)\bigr), \qquad
   M = A H, \qquad P = \bigl\lVert A A^\top - I \bigr\rVert_F^2 .

*Implementation:* :class:`generativeaikit.attention.systems.intra.DecomposableAttention`,
:class:`~generativeaikit.attention.systems.intra.StructuredSelfAttention` and
:func:`~generativeaikit.attention.systems.intra.redundancy_penalty`, on synthetic word-overlap and
topic tasks rather than SNLI, and with the hops over embeddings instead of a bidirectional
LSTM. The LSTM with intra-attention is not implemented.

*References:* J. Cheng, L. Dong and M. Lapata, "Long short-term memory-networks for machine
reading", *EMNLP* (2016), `arXiv:1601.06733 <https://arxiv.org/abs/1601.06733>`__;
A. P. Parikh, O. Täckström, D. Das and J. Uszkoreit, "A decomposable attention model for
natural language inference", *EMNLP* (2016),
`arXiv:1606.01933 <https://arxiv.org/abs/1606.01933>`__; Z. Lin et al., "A structured
self-attentive sentence embedding", *ICLR* (2017),
`arXiv:1703.03130 <https://arxiv.org/abs/1703.03130>`__.

.. minigallery:: ../../examples/attention/foundations/plot_19_self_attention_before_transformers.py

2017 -- Scaled dot-product attention
------------------------------------

The transformer scores every query against every key by a dot product divided by
:math:`\sqrt{d_k}`. With unit-variance entries a dot product has variance :math:`d_k`;
unscaled, wide heads saturate the softmax and its Jacobian, the only path for
gradients, vanishes:

.. math::

   \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V .

*Implementation:* :class:`generativeaikit.attention.systems.self_attention.SelfAttention`, a drop-in
replacement for :class:`~generativeaikit.neural.CausalSelfAttention`, and
:func:`~generativeaikit.attention.systems.transformer.softmax_saturation`, which measures the softmax collapse on
random inputs rather than in a trained translation model.

*References:* A. Vaswani et al., "Attention is all you need", *NeurIPS* (2017),
`arXiv:1706.03762 <https://arxiv.org/abs/1706.03762>`__.

.. minigallery:: ../../examples/attention/foundations/plot_03_scaled_dot_product.py

2017 -- Multi-head attention
----------------------------

The same paper runs :math:`h` attentions in parallel, each in a :math:`d/h`
subspace, and concatenates them. The parameter count does not depend on :math:`h`,
and the heads divide the work between them:

.. math::

   \mathrm{MultiHead}(X) = [\mathrm{head}_1; \dots; \mathrm{head}_h] W^O, \qquad
   \mathrm{head}_i = \mathrm{Attention}(X W_i^Q, X W_i^K, X W_i^V).

*Implementation:* :class:`generativeaikit.attention.systems.transformer.TransformerLM` with 1, 2, 4 and 8
heads on an 8-symbol copy task, and
:meth:`~generativeaikit.attention.systems.transformer.TransformerLM.attention_maps` to find the head that does the
lookup.

*References:* A. Vaswani et al., "Attention is all you need", *NeurIPS* (2017),
`arXiv:1706.03762 <https://arxiv.org/abs/1706.03762>`__, sec. 3.2.2.

.. minigallery:: ../../examples/attention/foundations/plot_04_multi_head.py

2017 -- Sinusoidal positions
----------------------------

Attention is permutation-equivariant, so the transformer adds a position vector to
each embedding: each pair of dimensions is a clock at its own frequency, and a shift by
:math:`k` is a fixed rotation, which the authors hoped would extrapolate to unseen
lengths:

.. math::

   PE_{p, 2i} = \sin\!\left(p / 10000^{2i/d}\right), \qquad
   PE_{p, 2i+1} = \cos\!\left(p / 10000^{2i/d}\right).

*Implementation:* :func:`generativeaikit.attention.systems.extrapolation.position_model` with
``"sinusoidal"`` and ``"learned"`` positions, trained short and tested at twice the
length on copy and recall with :func:`~generativeaikit.attention.systems.transformer.loss_by_position`. The
sinusoids are scaled by :math:`1/\sqrt{d}` so that they do not drown embeddings of
standard deviation 0.02.

*References:* A. Vaswani et al., "Attention is all you need", *NeurIPS* (2017),
`arXiv:1706.03762 <https://arxiv.org/abs/1706.03762>`__, sec. 3.5.

.. minigallery:: ../../examples/attention/positions/plot_05_sinusoidal_positions.py

2017 -- The encoder-decoder transformer
---------------------------------------

The transformer was introduced as a translator with two stacks. The encoder attends to the
whole source in both directions; each decoder layer attends causally to the target so far
and then, by *cross-attention*, to the encoder output :math:`M`. Decoder-only models such as
GPT keep the right-hand stack without this middle step:

.. math::

   \mathrm{CrossAttention}(Y, M) =
   \mathrm{softmax}\!\left(\frac{(Y W_Q)(M W_K)^\top}{\sqrt{d_k}}\right) M W_V .

*Implementation:* :class:`generativeaikit.attention.systems.encoder_decoder.EncoderDecoder` and
:class:`~generativeaikit.attention.systems.encoder_decoder.CrossAttention`, with pre-layer
normalization rather than the original post-layer placement. On reversed digits it finds the
anti-diagonal alignment that the recurrent model of 2014 learned, without recurrence.

*References:* A. Vaswani et al., "Attention is all you need", *NeurIPS* (2017),
`arXiv:1706.03762 <https://arxiv.org/abs/1706.03762>`__, sec. 3.1 and 3.2.3.

.. minigallery:: ../../examples/attention/foundations/plot_20_encoder_decoder_transformer.py

2018 -- Relative position representations
-----------------------------------------

Shaw, Uszkoreit and Vaswani add a learned vector for each clipped offset to the keys,
so attention sees "3 back" rather than "at 37", and no input length produces an
unseen embedding. A lookup farther than the clip distance becomes invisible:

.. math::

   e_{ij} = \frac{q_i \cdot \left(k_j + a_{\mathrm{clip}(j - i, -K, K)}\right)}{\sqrt{d_k}} .

*Implementation:* :class:`generativeaikit.attention.systems.positions.RelativeAttention` with key offsets
only (no value offsets) and :func:`~generativeaikit.attention.systems.positions.relative_buckets`, on copy and
recall rather than translation.

*References:* P. Shaw, J. Uszkoreit and A. Vaswani, "Self-attention with relative position
representations", *NAACL* (2018),
`arXiv:1803.02155 <https://arxiv.org/abs/1803.02155>`__.

.. minigallery:: ../../examples/attention/positions/plot_06_relative_positions.py

2019 -- Transformer-XL
----------------------

A language model trained on fixed segments forgets everything at each boundary. Dai and
colleagues cache the hidden states of the previous segment and let the next one attend to
them without sending gradients back, which needs scores that depend on the distance
:math:`i - j` only, with two learned vectors :math:`u, v` in place of a query position:

.. math::

   A_{ij} = q_i^\top k_j + q_i^\top W_R r_{i-j} + u^\top k_j + v^\top W_R r_{i-j} .

*Implementation:* :class:`generativeaikit.attention.systems.transformer_xl.TransformerXL` and
:class:`~generativeaikit.attention.systems.transformer_xl.XLAttention`, on text that repeats with a
period longer than the segment rather than on WikiText-103: without the memory the loss stays
at chance, with it the loss falls to nearly zero after one period.

*References:* Z. Dai et al., "Transformer-XL: attentive language models beyond a
fixed-length context", *ACL* (2019),
`arXiv:1901.02860 <https://arxiv.org/abs/1901.02860>`__.

.. minigallery:: ../../examples/attention/positions/plot_21_transformer_xl.py

2019 -- Sparse transformers
---------------------------

Child, Gray, Radford and Sutskever factorize full attention into heads that each
keep about :math:`\sqrt{n}` keys per query: a strided pattern of the last
:math:`\ell` keys and every :math:`\ell`-th key, or a fixed pattern of blocks. Each
layer costs :math:`O(n\sqrt{n})` and two layers still connect every pair:

.. math::

   A^{(1)}_i = \{ j : 0 \le i - j < \ell \}, \qquad
   A^{(2)}_i = \{ j : (i - j) \bmod \ell = 0 \}.

*Implementation:* :func:`generativeaikit.attention.systems.sparse.strided_mask`,
:func:`~generativeaikit.attention.systems.sparse.fixed_mask` and :class:`~generativeaikit.attention.systems.sparse.MaskedAttention`, with the
union of both heads' sets in every layer and dense masks rather than block-sparse
kernels; :func:`~generativeaikit.attention.systems.sparse.reachable` checks the two-hop connectivity.

*References:* R. Child, S. Gray, A. Radford and I. Sutskever, "Generating long sequences with
sparse transformers", `arXiv:1904.10509 <https://arxiv.org/abs/1904.10509>`__
(2019).

.. minigallery:: ../../examples/attention/efficiency/plot_10_sparse_transformers.py

2019 -- RMSNorm
---------------

Layer normalization subtracts the mean and divides by the standard deviation. Zhang and
Sennrich argued that only the rescaling matters and dropped the mean and the bias, for the
same quality in 7% to 64% less running time. Llama and most open models since use it:

.. math::

   \operatorname{RMSNorm}(x)_i = \frac{g_i\, x_i}{\sqrt{\tfrac1d \sum_j x_j^2}} .

*Implementation:* ``norm="rms"`` in
:class:`generativeaikit.attention.systems.transformer.TransformerLM`, and
:func:`generativeaikit.neural.rms_norm`. The example checks that the norm ignores the scale of
its input but not a shift, then trains one model with each norm on the copy task; it does not
measure the speed-up.

*References:* B. Zhang and R. Sennrich, "Root mean square layer normalization", *NeurIPS*
(2019), `arXiv:1910.07467 <https://arxiv.org/abs/1910.07467>`__.

.. minigallery:: ../../examples/attention/blocks/plot_24_rms_norm.py

2019 -- Multi-query attention
-----------------------------

At decode time a transformer re-reads every cached key and value, so memory
bandwidth limits it. Shazeer keeps a query per head but shares one key head and one
value head among all of them, dividing the cache by the number of heads:

.. math::

   \text{head}_h = \operatorname{softmax}\!\left(\frac{Q_h K^\top}{\sqrt{d_k}}\right) V,
   \qquad K = X W_K, \; V = X W_V \text{ shared by every } h .

*Implementation:* :class:`generativeaikit.attention.systems.kv.MultiQueryAttention` and
:func:`~generativeaikit.attention.systems.kv.cache_bytes`, compared on associative recall with the MLP widened to
equal parameter counts.

*References:* N. Shazeer, "Fast transformer decoding: one write-head is all you need",
`arXiv:1911.02150 <https://arxiv.org/abs/1911.02150>`__ (2019).

.. minigallery:: ../../examples/attention/efficiency/plot_11_multi_query.py

2020 -- Pre-layer normalization
-------------------------------

The original transformer normalizes after each residual sum and needs a learning-rate
warmup. Xiong and colleagues show that this post-LN placement gives uneven gradients
across layers at initialization, and that moving the normalization inside the branch
trains without warmup:

.. math::

   x_{l+1} = x_l + F\!\left(\operatorname{LN}(x_l)\right)
   \quad\text{instead of}\quad x_{l+1} = \operatorname{LN}(x_l + F(x_l)).

*Implementation:* :class:`generativeaikit.attention.systems.transformer.TransformerLM` with
``placement="pre"`` and ``"post"`` and :func:`~generativeaikit.attention.systems.transformer.layer_grad_norms`, a
6-layer model on a copy task rather than translation and BERT.

*References:* R. Xiong et al., "On layer normalization in the transformer architecture",
*ICML* (2020), `arXiv:2002.04745 <https://arxiv.org/abs/2002.04745>`__.

.. minigallery:: ../../examples/attention/blocks/plot_15_pre_layer_norm.py

2020 -- GLU variants in the feed-forward layer
----------------------------------------------

Shazeer replaces the first projection of the feed-forward layer with a gated linear
unit, the product of two projections, one through an activation. With the hidden width
cut to :math:`\tfrac83 d` to keep the parameter count, GEGLU and SwiGLU had the lowest
perplexity:

.. math::

   \operatorname{FFN}_{\mathrm{GLU}}(x) = \bigl(\sigma(xW) \odot xV\bigr)W_2 .

*Implementation:* :class:`generativeaikit.attention.systems.transformer.GatedMLP` through the ``mlp``
argument of :class:`~generativeaikit.attention.systems.transformer.TransformerLM`, in 2-layer character models of
about 25k parameters trained on Shakespeare for 800 steps rather than T5 on C4.

*References:* N. Shazeer, "GLU variants improve transformer",
`arXiv:2002.05202 <https://arxiv.org/abs/2002.05202>`__ (2020).

.. minigallery:: ../../examples/attention/blocks/plot_16_glu_variants.py

2020 -- Longformer
------------------

Beltagy, Peters and Cohan combine a sliding window, linear in the length, with
*global* attention on a few task-chosen tokens that attend to every position and are
attended to by every position, so any two tokens are two hops apart:

.. math::

   A_i = \{ j : |i - j| < w \} \cup G \cup
   \begin{cases} \{0, \dots, n - 1\} & i \in G \\ \varnothing & \text{otherwise.} \end{cases}

*Implementation:* :func:`generativeaikit.attention.systems.sparse.sliding_window_mask` with its global
tokens in a causal model, on a task whose first symbol must be repeated 15 positions
later, instead of long-document question answering.

*References:* I. Beltagy, M. E. Peters and A. Cohan, "Longformer: the long-document
transformer", `arXiv:2004.05150 <https://arxiv.org/abs/2004.05150>`__ (2020).

.. minigallery:: ../../examples/attention/efficiency/plot_14_longformer.py

2020 -- Reformer, Linformer and Performer
-----------------------------------------

Three papers of one year avoid the :math:`n \times n` matrix, each through a different
property of it. Reformer compares only the tokens that fall in the same hash bucket, because
the nearest keys dominate the softmax; Linformer projects the keys and values to
:math:`k \ll n` rows, because the matrix is close to low rank; Performer replaces the
exponential by positive random features, so the product can be taken from right to left:

.. math::

   h(x) = \arg\max\,[xR; -xR], \qquad
   \mathrm{softmax}\!\left(\frac{Q (EK)^\top}{\sqrt d}\right) FV, \qquad
   e^{q^\top k} = \mathbb{E}_{\omega \sim \mathcal{N}(0, I)}
   \left[e^{\omega^\top q - \|q\|^2/2}\, e^{\omega^\top k - \|k\|^2/2}\right] .

*Implementation:* :func:`generativeaikit.attention.systems.efficient.lsh_mask`,
:func:`~generativeaikit.attention.systems.efficient.linformer_attention` and
:func:`~generativeaikit.attention.systems.efficient.performer_attention`, tested on constructed
queries and keys rather than in trained models, and without Reformer's shared query-key
projection, sorting and reversible layers.

*References:* N. Kitaev, Ł. Kaiser and A. Levskaya, "Reformer: the efficient transformer",
*ICLR* (2020), `arXiv:2001.04451 <https://arxiv.org/abs/2001.04451>`__; S. Wang et al.,
"Linformer: self-attention with linear complexity",
`arXiv:2006.04768 <https://arxiv.org/abs/2006.04768>`__ (2020); K. Choromanski et al.,
"Rethinking attention with performers", *ICLR* (2021),
`arXiv:2009.14794 <https://arxiv.org/abs/2009.14794>`__.

.. minigallery:: ../../examples/attention/efficiency/plot_23_subquadratic_attention.py

2020 -- Query-key normalization
-------------------------------

Nothing bounds a dot product, so a growing query or key saturates the softmax. Henry and
colleagues normalized both and learned one scale :math:`g`, for translation with little data.
Dehghani and colleagues needed the same step to train a 22-billion-parameter vision
transformer, whose loss had diverged without it at around 8 billion:

.. math::

   \mathrm{softmax}\!\left(g\, \hat q\, \hat k^\top\right), \qquad
   \hat q = \frac{q}{\|q\|}, \quad \hat k = \frac{k}{\|k\|} .

*Implementation:* :class:`generativeaikit.attention.systems.stabilized.QKNormAttention`, in a
2-layer model on the copy task. At ten times the normal learning rate the largest logit of
standard attention runs into the thousands and the accuracy drops to one half; with
normalized queries and keys both stay in place.

*References:* A. Henry, P. R. Dachapally, S. Pawar and Y. Chen, "Query-key normalization for
transformers", *Findings of EMNLP* (2020),
`arXiv:2010.04245 <https://arxiv.org/abs/2010.04245>`__; M. Dehghani et al., "Scaling vision
transformers to 22 billion parameters",
`arXiv:2302.05442 <https://arxiv.org/abs/2302.05442>`__ (2023).

.. minigallery:: ../../examples/attention/blocks/plot_26_qk_norm.py

2021 -- Rank collapse
---------------------

Each attention layer replaces a token by an average of tokens, so attention alone makes them
all alike. Dong, Cordonnier and Loukas proved that without skip connections and feed-forward
layers the output tends to rank one at a rate doubly exponential in the depth :math:`L`, and
that either of the two counteracts it:

.. math::

   \bigl\| X^{(L)} - \mathbf{1} v^\top \bigr\| = O\!\left(\epsilon^{\,3^L}\right),
   \qquad \epsilon < 1 .

*Implementation:* :func:`generativeaikit.attention.systems.collapse.rank_collapse` and
:func:`~generativeaikit.attention.systems.collapse.rank_one_distance`, through random layers. The
logarithm of the distance grows about threefold per layer, and a skip connection keeps the
tokens apart.

*References:* Y. Dong, J.-B. Cordonnier and A. Loukas, "Attention is not all you need: pure
attention loses rank doubly exponentially with depth",
`arXiv:2103.03404 <https://arxiv.org/abs/2103.03404>`__ (2021).

.. minigallery:: ../../examples/attention/blocks/plot_25_rank_collapse.py

2021 -- Rotary position embeddings
----------------------------------

RoPE rotates each pair of query and key dimensions by an angle proportional to the
position. Rotations compose, so the score depends on the offset alone, with no learned
table:

.. math::

   \langle R_m q, R_n k \rangle = \langle q, R_{n - m} k \rangle, \qquad
   \theta_i = 10000^{-2i/d}.

*Implementation:* :class:`generativeaikit.attention.systems.positions.RotaryAttention`,
:func:`~generativeaikit.attention.systems.positions.rotary_angles` and :func:`~generativeaikit.attention.systems.positions.apply_rotary`, trained
short and tested long on copy and recall.

*References:* J. Su et al., "RoFormer: enhanced transformer with rotary position embedding",
`arXiv:2104.09864 <https://arxiv.org/abs/2104.09864>`__ (2021); *Neurocomputing* 568
(2024).

.. minigallery:: ../../examples/attention/positions/plot_07_rotary_embeddings.py

2022 -- ALiBi: attention with linear biases
-------------------------------------------

Press, Smith and Lewis drop position embeddings and subtract a penalty proportional
to distance from every logit, with a fixed geometric slope per head. A longer input
only adds keys with larger penalties, so the models extrapolate:

.. math::

   e_{ij} = \frac{q_i \cdot k_j}{\sqrt{d_k}} - m_h (i - j), \qquad m_h = 2^{-8h/H}.

*Implementation:* :class:`generativeaikit.attention.systems.positions.ALiBiAttention` and
:func:`~generativeaikit.attention.systems.positions.alibi_slopes`, on recall trained with 4 pairs and tested up to 8
rather than on WikiText-103.

*References:* O. Press, N. A. Smith and M. Lewis, "Train short, test long: attention with
linear biases enables input length extrapolation", *ICLR* (2022),
`arXiv:2108.12409 <https://arxiv.org/abs/2108.12409>`__.

.. minigallery:: ../../examples/attention/positions/plot_08_alibi.py

2023 -- Grouped-query attention
-------------------------------

Ainslie and colleagues interpolate between multi-head and multi-query attention:
query heads in :math:`G` groups share one key-value head each. A multi-head checkpoint
is converted by mean-pooling each group's key and value projections, then briefly
uptrained:

.. math::

   \text{head}_h = \operatorname{softmax}\!\left(
   \frac{Q_h K_{g(h)}^\top}{\sqrt{d_k}}\right) V_{g(h)}, \qquad
   g(h) = \left\lfloor \frac{h G}{H} \right\rfloor .

*Implementation:* :class:`generativeaikit.attention.systems.kv.GroupedQueryAttention` and
:func:`~generativeaikit.attention.systems.kv.mha_to_gqa`, converting a 4-head recall model to 4, 2 and 1 groups and
uptraining for 10% of its steps rather than 5% of T5's.

*References:* J. Ainslie et al., "GQA: training generalized multi-query transformer models
from multi-head checkpoints", *EMNLP* (2023),
`arXiv:2305.13245 <https://arxiv.org/abs/2305.13245>`__.

.. minigallery:: ../../examples/attention/efficiency/plot_12_grouped_query.py

2023 -- Position interpolation
------------------------------

To run a RoPE model beyond its trained length, Chen, Wong, Chen and Tian divide every
position by the extension factor, so the long input reuses the trained range of angles,
then fine-tune briefly; extrapolated attention scores can blow up while interpolated
ones stay bounded:

.. math::

   f'(x, m) = f\!\left(x, \frac{m}{s}\right), \qquad s = L'/L .

*Implementation:* the ``scale`` of :class:`generativeaikit.attention.systems.positions.RotaryAttention`,
extending recall models from 10 to 18 tokens. At 1.8 times the trained length the
result is mixed, as the example reports; the paper's gain is at 16 times.

*References:* S. Chen, S. Wong, L. Chen and Y. Tian, "Extending context window of large
language models via positional interpolation",
`arXiv:2306.15595 <https://arxiv.org/abs/2306.15595>`__ (2023).

.. minigallery:: ../../examples/attention/positions/plot_09_position_interpolation.py

2023 -- YaRN
------------

Position interpolation slows down every rotary pair, including the fast ones that tell
neighbours apart. Peng, Quesnelle, Fan and Shippole slow down only the pairs that do not
complete a turn within the trained context, keep the fast ones, blend in between, and sharpen
the softmax a little. Fine-tuning then took Llama 2 to 128k tokens:

.. math::

   \theta_i' = \left(\gamma_i + \frac{1 - \gamma_i}{s}\right) \theta_i, \qquad
   \sqrt{1/t} = 0.1 \ln s + 1 ,

with :math:`\gamma_i` falling from 1 for the fast pairs to 0 for the slow ones.

*Implementation:* :func:`generativeaikit.attention.systems.yarn.yarn_frequencies`,
:func:`~generativeaikit.attention.systems.yarn.yarn_temperature` and
:class:`~generativeaikit.attention.systems.yarn.YaRNAttention`. One layer trained at 16 tokens is run
at 64 without fine-tuning; only YaRN still finds both the previous and the first token.

*References:* B. Peng, J. Quesnelle, H. Fan and E. Shippole, "YaRN: efficient context window
extension of large language models",
`arXiv:2309.00071 <https://arxiv.org/abs/2309.00071>`__ (2023).

.. minigallery:: ../../examples/attention/positions/plot_22_yarn.py

2023 -- Attention sinks
-----------------------

Xiao and colleagues found why a sliding-window cache fails once the first token
leaves it: softmax weights sum to one, so heads with nothing to read park their mass on
the first token. Keeping a few initial keys beside the window (StreamingLLM) restores
the model:

.. math::

   \text{visible}(i) = \{\, j \le i : i - j < w \ \text{or}\ j < s \,\}.

*Implementation:* :func:`generativeaikit.attention.systems.sinks.sink_mass`,
:func:`~generativeaikit.attention.systems.sinks.streaming_mask` and :func:`~generativeaikit.attention.systems.sinks.sink_model`, an 85k-parameter
character model trained with a start token and loaded from a checkpoint. Its sink is
weak, so keeping it recovers only part of the windowed loss.

*References:* G. Xiao, Y. Tian, B. Chen, S. Han and M. Lewis, "Efficient streaming language
models with attention sinks", *ICLR* (2024),
`arXiv:2309.17453 <https://arxiv.org/abs/2309.17453>`__.

.. minigallery:: ../../examples/attention/streaming/plot_17_attention_sinks.py

2024 -- Multi-head latent attention
-----------------------------------

DeepSeek-V2 caches one low-rank latent per token and rebuilds every head's keys and
values from it. With :math:`d_c = 4 d_h` and a decoupled rotary key of width
:math:`d_h/2` (RoPE cannot pass through the absorbed up-projection), the cache is
:math:`\tfrac92 d_h` numbers per token and layer, that of GQA with 2.25 groups, and the
paper reports quality above multi-head attention and a 93.3% smaller cache than
DeepSeek 67B:

.. math::

   c_t = W^{DKV} x_t \in \mathbb{R}^{d_c}, \qquad
   k_t = W^{UK} c_t, \quad v_t = W^{UV} c_t .

*Implementation:* :class:`generativeaikit.attention.systems.kv.MultiHeadLatentAttention` and
:class:`~generativeaikit.attention.systems.kv.LatentCache`, without the decoupled rotary key (so with learned
positions), compared with MHA, GQA and MQA at equal parameters on recall. At this
tiny scale sharing heads keeps more quality per cache byte than the latent.

*References:* DeepSeek-AI, "DeepSeek-V2: a strong, economical, and efficient
mixture-of-experts language model",
`arXiv:2405.04434 <https://arxiv.org/abs/2405.04434>`__ (2024), sec. 2.1.

.. minigallery:: ../../examples/attention/efficiency/plot_13_latent_attention.py

2024 -- Differential transformer
--------------------------------

A softmax never gives a token exactly zero weight, so many irrelevant tokens together can
drown the relevant one. Ye and colleagues compute two attention maps and subtract one from
the other, which cancels what they have in common, as a differential amplifier does:

.. math::

   \left(\mathrm{softmax}\!\left(\frac{Q_1 K_1^\top}{\sqrt d}\right)
   - \lambda\, \mathrm{softmax}\!\left(\frac{Q_2 K_2^\top}{\sqrt d}\right)\right) V .

*Implementation:* :class:`generativeaikit.attention.systems.stabilized.DifferentialAttention`, with
the learned :math:`\lambda` of the paper. The example shows the cancellation on constructed
scores, not in a trained model: the share of the relevant token rises from 0.20 to 0.36 when
most of the noise is common to both maps, and not at all when it is not.

*References:* T. Ye et al., "Differential transformer", *ICLR* (2025),
`arXiv:2410.05258 <https://arxiv.org/abs/2410.05258>`__.

.. minigallery:: ../../examples/attention/blocks/plot_27_differential_transformer.py
