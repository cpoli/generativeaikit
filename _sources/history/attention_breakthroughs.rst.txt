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
attention by itself cannot tell where a token sits.

Most of what followed answers one of two questions. *Where is a token?* Relative
offsets, rotations and linear biases replaced absolute positions, each promising to
carry a model trained on short inputs to longer ones. *What does it cost?* Full
attention compares every pair of tokens and caches every key and value, so sparse
patterns, sliding windows, shared key-value heads, low-rank latents and attention
sinks trade a little quality for memory. Pre-LN and gated feed-forward layers changed
the block around attention.

This chronology traces those ideas through :mod:`generativeaikit.attention`. Every variant is a
drop-in replacement for :class:`~generativeaikit.neural.CausalSelfAttention` inside one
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

2024 -- Multi-head latent attention [check]
-------------------------------------------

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
