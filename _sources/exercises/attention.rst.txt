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
