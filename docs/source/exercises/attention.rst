Exercises: generativeaikit.attention
====================================

.. include:: /_generated/nav/attention.rst

Each problem comes from the exercise at the end of a gallery example. Try it in the
example's notebook first, then open the solution. Every solution is run by the
documentation build's doctests, so its code is known to work.

The solutions share this setup:

.. doctest::

   >>> at, nn = generativeaikit.attention, generativeaikit.neural
   >>> rng = np.random.default_rng(0)

1. Scaled dot product: the variance of q · k
--------------------------------------------

From :doc:`/api/gallery/attention/foundations/plot_03_scaled_dot_product`. If the
entries of :math:`q, k \in \mathbb{R}^{d_k}` are independent with mean 0 and variance
1, what is the variance of :math:`q \cdot k`? Check it numerically.

.. dropdown:: Solution

   .. doctest::

      >>> for d in (4, 16, 64):
      ...     q, k = rng.normal(size=(2, 100_000, d))
      ...     print(d, round(float((q * k).sum(1).var()) / d, 1))
      4 1.0
      16 1.0
      64 1.0

   Each product :math:`q_i k_i` has mean :math:`E[q_i]E[k_i] = 0` and variance
   :math:`E[q_i^2]E[k_i^2] = 1`, and the :math:`d_k` products are independent, so the
   variances add: :math:`\operatorname{Var}(q \cdot k) = d_k`. Dividing by
   :math:`\sqrt{d_k}` brings the logits back to unit variance at every width.

2. Multi-head attention: parameters do not depend on the head count
-------------------------------------------------------------------

From :doc:`/api/gallery/attention/foundations/plot_04_multi_head`. Count the
parameters of a multi-head layer of width :math:`d` and show that they do not depend
on :math:`h`.

.. dropdown:: Solution

   .. doctest::

      >>> [at.SelfAttention(32, h).num_parameters() for h in (1, 2, 4, 8)]
      [4224, 4224, 4224, 4224]
      >>> d = 32
      >>> 3 * (d * d + d) + (d * d + d)
      4224

   Each head projects to :math:`d/h` dimensions, so the :math:`h` query projections
   together form one :math:`d \times d` matrix, and likewise for keys and values. With
   the output projection that is :math:`4(d^2 + d)` parameters with biases, whatever
   :math:`h`.

3. Multi-query attention: the parameter saving
----------------------------------------------

From :doc:`/api/gallery/attention/efficiency/plot_11_multi_query`. How many
parameters per layer does multi-query attention save over multi-head attention with
:math:`H` heads?

.. dropdown:: Solution

   .. doctest::

      >>> d, H = 32, 4
      >>> saved = at.SelfAttention(d, H).num_parameters() - at.MultiQueryAttention(d, H).num_parameters()
      >>> saved, 2 * (d + 1) * (d - d // H)
      (1584, 1584)

   The key and value projections shrink from :math:`d \times d` to
   :math:`d \times d/H` each, biases included, a saving of
   :math:`2(d + 1)(d - d/H)`. The example adds it back to the MLP: each extra hidden
   unit costs :math:`2d + 1` parameters, so about :math:`2(d+1)(d - d/H)/(2d + 1)`
   units restore the count.

4. Sinusoidal positions: dot products depend on the offset
----------------------------------------------------------

From :doc:`/api/gallery/attention/positions/plot_05_sinusoidal_positions`. Show
that :math:`PE_p \cdot PE_{p+k}` depends on :math:`k` only.

.. dropdown:: Solution

   .. doctest::

      >>> pe = nn.sinusoidal_positions(64, 16)
      >>> dots = [pe[p] @ pe[p + 5] for p in range(50)]
      >>> bool(np.allclose(dots, dots[0]))
      True

   For one frequency :math:`\omega_i`, the pair contributes
   :math:`\sin(\omega_i p)\sin(\omega_i (p+k)) + \cos(\omega_i p)\cos(\omega_i (p+k))
   = \cos(\omega_i k)`, so :math:`PE_p \cdot PE_{p+k} = \sum_i \cos(\omega_i k)`,
   independent of :math:`p`.

5. Rotary embeddings: the offset property
-----------------------------------------

From :doc:`/api/gallery/attention/positions/plot_07_rotary_embeddings`. Prove that
:math:`\langle R_m q, R_n k\rangle = \langle q, R_{n-m} k\rangle` for one pair of
dimensions, and check that rotary scores depend on the offset alone.

.. dropdown:: Solution

   .. doctest::

      >>> def R(a):
      ...     return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
      >>> bool(np.allclose(R(2 * 0.7).T @ R(5 * 0.7), R(3 * 0.7)))
      True
      >>> q, k = rng.normal(size=(2, 8))
      >>> def score(m, n):
      ...     rq = at.apply_rotary(nn.Tensor(q[None, None, None]), [m]).data
      ...     rk = at.apply_rotary(nn.Tensor(k[None, None, None]), [n]).data
      ...     return float((rq * rk).sum())
      >>> bool(np.allclose([score(m, m + 3) for m in range(6)], score(0, 3)))
      True

   A rotation is orthogonal, :math:`R_m^\top = R_{-m}`, and rotations by angles
   :math:`a` and :math:`b` compose to one by :math:`a + b`. So
   :math:`(R_m q)^\top R_n k = q^\top R_{-m} R_n k = q^\top R_{n-m} k`. Every pair of
   dimensions is rotated at its own frequency, and the score is a sum over pairs.

6. Sparse transformers: the best stride
---------------------------------------

From :doc:`/api/gallery/attention/efficiency/plot_10_sparse_transformers`. About how
many pairs does the strided pattern keep for length :math:`n` and stride
:math:`\ell`, and which stride minimizes them?

.. dropdown:: Solution

   .. doctest::

      >>> {l: int((~at.strided_mask(64, l)).sum()) for l in (4, 8, 16)}
      {4: 730, 8: 708, 16: 1000}
      >>> int(64 * 65 / 2)
      2080

   Each query keeps about :math:`\ell` local keys and :math:`n/\ell` strided ones,
   about :math:`n(\ell + n/\ell)` pairs. The derivative :math:`n(1 - n/\ell^2)`
   vanishes at :math:`\ell = \sqrt n`, giving :math:`2n\sqrt n` pairs, here 708 at
   :math:`\ell = 8` against 2080 for dense causal attention.

7. Longformer: layers without global tokens
-------------------------------------------

From :doc:`/api/gallery/attention/efficiency/plot_14_longformer`. How many layers
does a causal window of :math:`w = 4` need to carry the first symbol to position 15
without global tokens?

.. dropdown:: Solution

   .. doctest::

      >>> m = at.sliding_window_mask(16, 4)
      >>> [bool(at.reachable([m] * L)[15, 0]) for L in (2, 3, 4, 5)]
      [False, False, False, True]

   A window of :math:`w` keys reaches :math:`w - 1` positions back per layer, so
   :math:`\lceil 15 / 3 \rceil = 5` layers are needed. One global token at position
   0 makes it one hop at any depth.

8. GLU variants: equal weights
------------------------------

From :doc:`/api/gallery/attention/blocks/plot_16_glu_variants`. Show that a gated
layer of width :math:`\tfrac83 d` and an ungated one of width :math:`4d` have the same
number of weights.

.. dropdown:: Solution

   .. doctest::

      >>> d = 48
      >>> 3 * d * (8 * d // 3), 2 * d * (4 * d)
      (18432, 18432)

   The ungated layer has :math:`W_1` and :math:`W_2`, :math:`2 \cdot d \cdot 4d =
   8d^2` weights. The gated one has :math:`W`, :math:`V` and :math:`W_2`, each
   :math:`d \times \tfrac83 d`, so :math:`3 \cdot \tfrac83 d^2 = 8d^2`. When
   :math:`\tfrac83 d` is not an integer it is rounded, so the counts differ slightly,
   as in the example.

9. Attention sinks: scored pairs
--------------------------------

From :doc:`/api/gallery/attention/streaming/plot_17_attention_sinks`. With window
:math:`w` and :math:`s` sinks over a stream of length :math:`n`, how many query-key
pairs are scored? Compare with dense attention.

.. dropdown:: Solution

   .. doctest::

      >>> n, w, s = 64, 8, 1
      >>> int((~at.streaming_mask(n, w, sinks=s)).sum())
      540
      >>> w * (w + 1) // 2 + (n - w) * (w + s), n * (n + 1) // 2
      (540, 2080)

   The first :math:`w` queries see all earlier keys, :math:`w(w+1)/2` pairs (the
   sinks are inside the window). Each later query sees :math:`w` window keys and
   :math:`s` sinks, assuming :math:`s \le n - w`: :math:`(n - w)(w + s)` pairs. That is
   linear in :math:`n`, against :math:`n(n+1)/2` for dense attention.

10. Pointer networks: longer lists
----------------------------------

From :doc:`/api/gallery/attention/foundations/plot_18_pointer_networks`. How many
parameters does the network gain when the lists grow from 8 to 80 numbers?

.. dropdown:: Solution

   .. doctest::

      >>> net = at.PointerNetwork(1, 32, rng=0)
      >>> size = sum(p.data.size for p in net.parameters())
      >>> [net.decode(np.random.default_rng(0).random((1, n, 1))).shape for n in (8, 80)]
      [(1, 8), (1, 80)]
      >>> size == sum(p.data.size for p in net.parameters())
      True

   None. The output at each step is a softmax over the scores :math:`v^\top \tanh(W_1 e_j +
   W_2 d_i)`, one per input element, and :math:`v, W_1, W_2` do not depend on their number. A
   decoder with an output layer would need one more row per position.

11. Structured self-attention: identical hops
---------------------------------------------

From :doc:`/api/gallery/attention/foundations/plot_19_self_attention_before_transformers`. What is :math:`P = \lVert AA^\top - I\rVert_F^2` when all :math:`r` hops put all their
weight on the same word?

.. dropdown:: Solution

   .. doctest::

      >>> for r in (2, 3, 5):
      ...     a = np.zeros((1, r, 7))
      ...     a[:, :, 4] = 1.0
      ...     print(r, round(float(at.redundancy_penalty(nn.Tensor(a)).data), 6))
      2 2.0
      3 6.0
      5 20.0

   Every entry of :math:`AA^\top` is 1. Subtracting :math:`I` clears the diagonal and leaves
   :math:`r^2 - r` ones, so :math:`P = r(r - 1)`. The smallest value, 0, needs every hop on a
   single word of its own.

12. Encoder-decoder transformer: which masks
--------------------------------------------

From :doc:`/api/gallery/attention/foundations/plot_20_encoder_decoder_transformer`. Which of the three attention layers need a causal mask?

.. dropdown:: Solution

   .. doctest::

      >>> net = at.EncoderDecoder(10, 16, 1, 2, rng=0)
      >>> src, tgt = np.array([[1, 2, 3, 4]]), np.array([[5, 6, 7, 8]])
      >>> late_tgt, late_src = tgt.copy(), src.copy()
      >>> late_tgt[0, 3], late_src[0, 3] = 0, 0
      >>> base = net(src, tgt).data[0, 0]
      >>> np.allclose(net(src, late_tgt).data[0, 0], base)
      True
      >>> np.allclose(net(late_src, tgt).data[0, 0], base)
      False

   Only the decoder's self-attention, because the target is generated from left to right: the
   first output does not change with the last target token. The source is known in full before
   decoding starts, so encoder self-attention and cross-attention see all of it, and the first
   output does change with the last source token.

13. Transformer-XL: how far back
--------------------------------

From :doc:`/api/gallery/attention/positions/plot_21_transformer_xl`. With :math:`L`
layers and a memory of :math:`M` states, how far back can a token be influenced from?

.. dropdown:: Solution

   .. doctest::

      >>> M, x = 4, np.random.default_rng(0).integers(0, 8, (1, 24))
      >>> def reach(layers):
      ...     net = at.TransformerXL(8, 16, layers, 2, memory=M, seed=0)
      ...     def last(tokens):
      ...         memory = None
      ...         for t in range(24):
      ...             logits, memory = net(tokens[:, t : t + 1], memory)
      ...         return logits.data[0, -1]
      ...     base, far = last(x), 0
      ...     for back in range(1, 24):
      ...         y = x.copy()
      ...         y[0, 23 - back] = (y[0, 23 - back] + 1) % 8
      ...         if not np.allclose(last(y), base, rtol=1e-9, atol=1e-12):
      ...             far = back
      ...     return far
      >>> [reach(layers) for layers in (1, 2, 3)]
      [4, 8, 12]

   :math:`L M` tokens when the tokens arrive one at a time. A state of layer :math:`l` is
   computed from cached states of layer :math:`l - 1` up to :math:`M` places back, and each of
   those saw :math:`M` places further, so every layer adds :math:`M`. With segments of
   :math:`T` tokens the last token of a segment gains up to :math:`T - 1` places per layer.
   Training does not send gradients that far, because the cache is cut off from them.

14. YaRN: the temperature
-------------------------

From :doc:`/api/gallery/attention/positions/plot_22_yarn`. By what factor does YaRN multiply
the logits when the context grows 32-fold?

.. dropdown:: Solution

   .. doctest::

      >>> round(at.yarn_temperature(32) ** 2, 3)
      1.813

   Queries and keys are each multiplied by :math:`\sqrt{1/t} = 0.1 \ln s + 1`, so the logits
   are multiplied by its square, :math:`(0.1 \ln 32 + 1)^2 \approx 1.81`. A longer context has
   more keys among which the softmax must divide its weight, and the sharper distribution
   compensates for that.

15. Performer: the break-even length
------------------------------------

From :doc:`/api/gallery/attention/efficiency/plot_23_subquadratic_attention`. At
which sequence length does a Performer with :math:`m = 256` features need fewer
multiplications than full attention?

.. dropdown:: Solution

   .. doctest::

      >>> d, m = 64, 256
      >>> full = lambda n: 2 * n * n * d
      >>> performer = lambda n: 4 * n * m * d
      >>> next(n for n in range(1, 10_000) if performer(n) < full(n))
      513

   Full attention forms :math:`QK^\top` and multiplies it by :math:`V`, :math:`2 n^2 d`
   multiplications. The Performer maps :math:`Q` and :math:`K` to features (:math:`2nmd`), then
   computes :math:`\phi(K)^\top V` and :math:`\phi(Q)(\cdot)` (another :math:`2nmd`). It is
   cheaper when :math:`n > 2m`, here beyond 512 tokens. This leaves out the exponentials and
   the normalization, which are of lower order in :math:`d`.

16. RMSNorm and layer norm
--------------------------

From :doc:`/api/gallery/attention/blocks/plot_24_rms_norm`. Show that layer norm is RMSNorm
applied to the centred vector.

.. dropdown:: Solution

   .. doctest::

      >>> x = np.random.default_rng(0).normal(3.0, 2.0, (4, 32))
      >>> centred = x - x.mean(-1, keepdims=True)
      >>> layer = centred / x.std(-1, keepdims=True)
      >>> np.allclose(nn.rms_norm(nn.Tensor(centred), eps=1e-12).data, layer, rtol=1e-6)
      True

   The standard deviation of :math:`x` is the root mean square of :math:`x - \bar x`, so
   :math:`(x - \bar x)/\sigma = (x - \bar x)/\operatorname{RMS}(x - \bar x)`. The two norms
   agree for inputs whose mean is already zero.

17. Rank collapse: no way back
------------------------------

From :doc:`/api/gallery/attention/blocks/plot_25_rank_collapse`. Why does a token average
:math:`\mathbf 1 v^\top` stay of rank one in every later attention layer?

.. dropdown:: Solution

   .. doctest::

      >>> x = np.tile(np.random.default_rng(0).normal(size=16), (1, 6, 1))
      >>> y = at.SelfAttention(16, 2, rng=0, causal=False)(nn.Tensor(x)).data[0]
      >>> bool(np.isclose(at.rank_one_distance(y), 0.0, atol=1e-12))
      True

   The rows of the attention matrix :math:`P` sum to one, so :math:`P \mathbf 1 = \mathbf 1`
   and :math:`P\, \mathbf 1 v^\top W = \mathbf 1 (W^\top v)^\top`, again one row repeated. The
   tokens are equal, so no choice of weights can tell them apart. A skip connection does not
   undo the collapse either; it prevents it, by adding the tokens' own differences back while
   they still exist.

18. QK-norm: the largest weight
-------------------------------

From :doc:`/api/gallery/attention/blocks/plot_26_qk_norm`. With :math:`n` keys and
scale :math:`g`, what is the largest weight a normalized query can give one key?

.. dropdown:: Solution

   .. doctest::

      >>> n, g = 64, 5.0
      >>> z = np.full(n, -g)
      >>> z[0] = g
      >>> p = np.exp(z) / np.exp(z).sum()
      >>> bool(np.isclose(p[0], 1 / (1 + (n - 1) * np.exp(-2 * g)), rtol=1e-6))
      True
      >>> round(float(p[0]), 4)
      0.9971

   Every logit lies in :math:`[-g, g]`. The weight is largest when the chosen key is parallel to
   the query and all the others point the other way:
   :math:`1 / \bigl(1 + (n - 1) e^{-2g}\bigr)`. A longer input therefore needs a larger
   :math:`g`, which is why Henry et al. start it at a value that grows with the length.

19. Differential transformer: full cancellation
-----------------------------------------------

From :doc:`/api/gallery/attention/blocks/plot_27_differential_transformer`. For which :math:`\lambda` do the weights of two identical maps vanish, and what does the
layer then output?

.. dropdown:: Solution

   .. doctest::

      >>> p = np.exp(np.random.default_rng(0).normal(size=(5, 5)))
      >>> p /= p.sum(-1, keepdims=True)
      >>> [round(float((p - lam * p).sum(-1).mean()), 6) for lam in (0.0, 0.8, 1.0)]
      [1.0, 0.2, 0.0]

   For :math:`\lambda = 1`, and the layer outputs zero. In general the rows of
   :math:`P_1 - \lambda P_2` sum to :math:`1 - \lambda`, so most of the signal is subtracted
   along with the noise; the layer normalizes each head afterwards to restore the scale, which
   it can only do while the difference is not zero.
