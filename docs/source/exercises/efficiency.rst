Exercises: generativeaikit.efficiency
=====================================

.. include:: /_generated/nav/efficiency.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build, so its code is known to work. The problems
follow the order of :doc:`the history page </history/efficiency_breakthroughs>`.
They use random layers and closed forms and each runs in under a second; the
exercises that retrain or fine-tune the TinyGPT checkpoint are left to the
notebooks.

.. testsetup:: *

   ef = generativeaikit.efficiency

1. MUNGE: the local-variance parameter
--------------------------------------

From :doc:`/api/gallery/efficiency/distillation/plot_04_munge`. Sweep
:math:`s` over 0.5, 1, 2, 5 and 20. What happens to the spread of the
pseudo-data at each end of the range?

.. dropdown:: Solution

   The resampled attribute has standard deviation :math:`|e_a - e'_a| / s`, so
   a small :math:`s` scatters pseudo-points away from the data and a large one
   collapses them onto the segment between neighbours. Measure the mean
   distance from each pseudo-point to the nearest training point:

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> x = rng.normal(size=(200, 2))
      >>> for s in (0.5, 1, 2, 5, 20):
      ...     z = ef.munge(x, 2000, s=s, seed=1)
      ...     gap = np.sqrt(((z[:, None] - x[None]) ** 2).sum(-1)).min(1).mean()
      ...     print(s, round(float(gap), 3))
      0.5 0.08
      1 0.056
      2 0.048
      5 0.041
      20 0.034

   At :math:`s = 20` the pseudo-data hugs the training set and adds little
   new coverage; at :math:`s = 0.5` it leaves the data manifold, where the
   teacher's labels are less trustworthy. The student's fidelity peaks in
   between, near the paper's :math:`s = 1`.

2. Distillation at high temperature
-----------------------------------

From :doc:`/api/gallery/efficiency/distillation/plot_05_knowledge_distillation`.
Show that for large :math:`T`, :math:`T(q_{T,i} - p_{T,i}) \approx (z_i -
v_i)/K` when both logit vectors have zero mean. What extra term appears when
they do not?

.. dropdown:: Solution

   Expand :math:`e^{z_i/T} \approx 1 + z_i/T`, so
   :math:`q_i \approx (1 + z_i/T)/(K + \sum_j z_j/T)`. With zero-mean logits
   :math:`q_i - p_i \approx (z_i - v_i)/(K T)`. Otherwise the denominators
   contribute :math:`-(\bar z - \bar v)/(K T)`: the softmax ignores a shift of
   the logits, so only the centred difference is matched.

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> z, v = rng.normal(size=5), rng.normal(size=5)
      >>> z, v = z - z.mean(), v - v.mean()
      >>> for T in (10.0, 100.0, 1000.0):
      ...     g = T * (ef.soft_targets(z, T) - ef.soft_targets(v, T))
      ...     print(T, f"{np.abs(g - (z - v) / 5).max():.1e}")
      10.0 8.5e-03
      100.0 8.1e-04
      1000.0 8.1e-05
      >>> zs, vs = z + 1.0, v - 2.0
      >>> g = 1000.0 * (ef.soft_targets(zs, 1000.0) - ef.soft_targets(vs, 1000.0))
      >>> bool(np.allclose(g, (zs - vs) / 5, atol=1e-3))
      False
      >>> bool(np.allclose(g, (zs - vs - (zs - vs).mean()) / 5, atol=1e-3))
      True

   The error falls as :math:`1/T`, the next term of the expansion.

3. Online softmax with values
-----------------------------

From :doc:`/api/gallery/efficiency/attention/plot_09_online_softmax`. Extend
the online pass to also accumulate :math:`\sum_j e^{x_j - m} v_j` for a value
vector :math:`v`, and show that one pass gives
:math:`\operatorname{softmax}(x)^\top v` without storing the probabilities.

.. dropdown:: Solution

   The accumulator is rescaled by the same factor :math:`e^{m_{j-1} - m_j}` as
   the normalizer, so at the end both carry the factor :math:`e^{-m}` and their
   ratio is the attention output. This is FlashAttention's inner loop.

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> x, V = rng.normal(scale=10, size=300), rng.normal(size=(300, 4))
      >>> m, d, acc = -np.inf, 0.0, np.zeros(4)
      >>> for xj, vj in zip(x, V):
      ...     new = max(m, xj)
      ...     c = np.exp(m - new)
      ...     d, acc, m = d * c + np.exp(xj - new), acc * c + np.exp(xj - new) * vj, new
      >>> bool(np.allclose(acc / d, ef.online_softmax(x).probs @ V))
      True

4. Switch Transformers: the auxiliary loss at :math:`P = f`
-----------------------------------------------------------

From :doc:`/api/gallery/efficiency/experts/plot_12_switch`. Show that when
:math:`P = f`, the auxiliary loss equals :math:`E \lVert f \rVert^2 \ge 1`,
with equality only at a uniform load. Which load of 64 tokens over 8 experts
maximizes it?

.. dropdown:: Solution

   With :math:`P = f`, :math:`E \sum_i f_i P_i = E \lVert f \rVert^2`. By
   Cauchy-Schwarz :math:`1 = (\sum_i f_i)^2 \le E \sum_i f_i^2`, with equality
   only when every :math:`f_i = 1/E`. The maximum, :math:`E`, is reached when
   every token goes to one expert.

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> E, N = 8, 64
      >>> def aux(load):
      ...     f = np.asarray(load) / N
      ...     return float(E * np.sum(f**2))
      >>> aux([8] * 8), aux([9, 8, 8, 8, 8, 8, 8, 7]), aux([64, 0, 0, 0, 0, 0, 0, 0])
      (1.0, 1.00390625, 8.0)

5. LLM.int8(): the float share of the product
---------------------------------------------

From :doc:`/api/gallery/efficiency/quantization/plot_13_llm_int8`. Count the
fraction of the multiply-adds that run in floating point and sweep the
threshold. What fraction of features is kept in float?

.. dropdown:: Solution

   Each outlier feature :math:`j` contributes one rank-one product
   :math:`X_{:,j} W_{j,:}`, so the float share is the number of outlier
   features over the inner dimension. On a layer with two large outlier
   features and one moderate one:

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> x = rng.normal(size=(32, 64))
      >>> x[:, [3, 17]] *= 30
      >>> x[:, 40] *= 8
      >>> W = 0.1 * rng.normal(size=(64, 16))
      >>> for c in (1, 6, 40):
      ...     r = ef.llm_int8_matmul(x, W, threshold=c)
      ...     err = np.abs(r.out - x @ W).max()
      ...     print(c, r.outliers.size, round(r.outliers.size / 64, 3), f"{err:.3f}")
      1 64 1.0 0.000
      6 3 0.047 0.027
      40 2 0.031 0.087

   At :math:`c = 1` every feature is an outlier and the product is all float;
   at the paper's :math:`c = 6` under 5% of the work is in float, and raising
   the threshold past the moderate feature puts it back in int8, where its
   large range costs precision for the whole row.

6. FlashAttention: the SRAM size
--------------------------------

From :doc:`/api/gallery/efficiency/attention/plot_14_flash_attention`. Hold
:math:`N = 1024` and :math:`d = 16` and sweep the SRAM size
:math:`M \in \{1024, 4096, 16384, 65536\}`. Confirm that the traffic falls
roughly as :math:`1/M` until a single tile holds all keys.

.. dropdown:: Solution

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> N, d = 1024, 16
      >>> q, k, v = (rng.normal(size=(N, d)) for _ in range(3))
      >>> naive = ef.naive_attention(q, k, v)
      >>> for M in (1024, 4096, 16384, 65536):
      ...     br, bc = ef.block_sizes(M, d)
      ...     r = ef.flash_attention(q, k, v, br, bc)
      ...     print(M, bc, r.reads + r.writes, round((r.reads + r.writes) / (naive.reads + naive.writes), 3))
      1024 16 3440640 0.807
      4096 64 884736 0.208
      16384 256 245760 0.058
      65536 1024 86016 0.02

   Each fourfold increase of :math:`M` cuts the traffic about fourfold, the
   :math:`N^2 d^2 / M` law, until :math:`M = 65536`, where one key block holds
   all :math:`N` keys: the traffic is then close to the :math:`\Theta(N d)`
   floor of reading the inputs once.

7. QLoRA: the NF4 block size
----------------------------

From :doc:`/api/gallery/efficiency/adaptation/plot_19_qlora`. Quantize with
``quantize_to_levels`` at block sizes 16, 64 and 256. How does the relative
weight error grow, and how many bits per weight does each block size cost once
the float scales are counted?

.. dropdown:: Solution

   Each block stores one 32-bit absmax scale, so the cost is
   :math:`4 + 32/b` bits per weight. A larger block has a larger maximum, so
   the 16 levels are spread wider and the error grows, but slowly.

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> w = rng.normal(size=(64, 256))
      >>> for b in (16, 64, 256):
      ...     q = ef.quantize_to_levels(w, ef.nf4_levels(), block=b)
      ...     err = np.linalg.norm(q.dequantize() - w) / np.linalg.norm(w)
      ...     print(b, f"{err:.3f}", 4 + 32 / b)
      16 0.080 6.0
      64 0.092 4.5
      256 0.099 4.125

   Block size 64, the paper's choice, costs half a bit per weight; QLoRA's
   double quantization stores the scales in 8 bits to bring that down to
   about 0.127 bits.
