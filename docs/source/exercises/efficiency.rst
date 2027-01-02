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

3. Binarized networks: where the estimator is exact
---------------------------------------------------

From :doc:`/api/gallery/efficiency/quantization/plot_22_binary_networks`.
BinaryConnect also rounds at random: :math:`w^b = 1` with probability
:math:`\operatorname{clip}((w + 1)/2, 0, 1)`, else :math:`-1`. Compute the mean of
:math:`w^b`. What is its derivative with respect to :math:`w`?

.. dropdown:: Solution

   With :math:`p` the probability of 1, the mean is :math:`2p - 1 = \operatorname{clip}(w, -1, 1)`.
   Its derivative is 1 for :math:`|w| < 1` and 0 outside, which is the straight-through gradient.

   .. doctest::

      >>> from generativeaikit import neural as nn
      >>> w = np.array([-1.5, -0.5, 0.0, 0.3, 2.0])
      >>> p = np.clip((w + 1) / 2, 0, 1)
      >>> draws = np.random.default_rng(0).random((100_000, 5)) < p
      >>> bool(np.allclose((2 * draws - 1).mean(axis=0), np.clip(w, -1, 1), atol=0.02))
      True
      >>> x = nn.Tensor(w, requires_grad=True)
      >>> ef.binarize(x).sum().backward()
      >>> x.grad.tolist()
      [0.0, 1.0, 1.0, 1.0, 0.0]

   So the estimator is the exact gradient of the expected weight. It is biased as a gradient of
   the loss, which is not linear in the weights.

4. Sequence-level distillation: the best sequence
-------------------------------------------------

From :doc:`/api/gallery/efficiency/distillation/plot_28_sequence_distillation`.
A teacher gives probability 0.4 to "a b", 0.35 to "c d" and 0.25 to "c e". What does a student
trained on the teacher's best sequence output greedily? And one that matches the teacher's
distribution of each word exactly?

.. dropdown:: Solution

   The first student has seen only "a b" and writes it. The second starts with the likelier first
   word, which is "c" with :math:`0.35 + 0.25 = 0.6`, and goes on with "d":

   .. doctest::

      >>> teacher = {"a b": 0.4, "c d": 0.35, "c e": 0.25}
      >>> first = {}
      >>> for text, p in teacher.items():
      ...     first[text[0]] = first.get(text[0], 0.0) + p
      >>> word = max(first, key=first.get)
      >>> greedy = max((t for t in teacher if t[0] == word), key=teacher.get)
      >>> greedy, teacher[greedy], max(teacher, key=teacher.get)
      ('c d', 0.35, 'a b')

   A perfect copy of every word distribution still needs a search to find the best sequence.
   Sequence-level training moves that search to the teacher, before the student is trained.

5. Online softmax with values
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

6. Adapters: why they cannot be merged
--------------------------------------

From :doc:`/api/gallery/efficiency/adaptation/plot_23_adapters`.
A LoRA update merges into the frozen weight after training. Can an adapter be merged in the
same way? Look at :math:`f(x) + f(-x) - 2 f(0)` for the adapted layer :math:`f`.

.. dropdown:: Solution

   The expression is zero for every affine map :math:`f(x) = xW + b`. LoRA keeps the layer affine,
   so one matrix can replace it. The adapter has a nonlinearity inside:

   .. doctest::

      >>> from generativeaikit import neural as nn
      >>> x = np.random.default_rng(1).normal(size=(4, 6))
      >>> def bend(f):
      ...     f0, up, down = (f(nn.Tensor(a)).data for a in (0 * x, x, -x))
      ...     return float(np.abs(up + down - 2 * f0).max())
      >>> lora = ef.LoRALinear(nn.Linear(6, 4, rng=0), rank=2, rng=1)
      >>> adapter = ef.AdapterLinear(nn.Linear(6, 4, rng=0), bottleneck=2, rng=1)
      >>> for layer in (lora, adapter):  # stand-ins for trained weights
      ...     for p in ef.trainable_parameters(layer):
      ...         p.data = np.random.default_rng(2).normal(size=p.shape)
      >>> bend(lora) < 1e-12, bend(adapter) > 0.1
      (True, True)

   It cannot be merged: an adapter stays in the network as two more layers, run one after the
   other, at every step of inference.

7. Head pruning: two identical heads
------------------------------------

From :doc:`/api/gallery/efficiency/pruning/plot_29_head_pruning`.
Two heads compute exactly the same output. What does removing one of them do to the layer,
and what does removing both do? Can an importance measured one head at a time see this?

.. dropdown:: Solution

   Head :math:`i` adds :math:`h_i U_i` to the layer's output, with :math:`U_i` its rows of the output
   matrix. With :math:`h_1 = h_2 = h`, removing one changes the output by :math:`h U_i` and removing
   both by :math:`h (U_1 + U_2)`. Compare :math:`U_2 = U_1` with :math:`U_2 = -U_1`:

   .. doctest::

      >>> from generativeaikit import neural as nn
      >>> x = nn.Tensor(np.random.default_rng(1).normal(size=(1, 5, 6)))
      >>> def change(sign, keep):
      ...     full = nn.CausalSelfAttention(6, 3, rng=0)
      ...     W, U = full.qkv.weight.data, full.proj.weight.data
      ...     for block in (0, 6, 12):  # q, k and v of head 1 copy those of head 0
      ...         W[:, block + 2 : block + 4] = W[:, block : block + 2]
      ...     full.qkv.bias.data[...] = 0.0
      ...     U[2:4] = sign * U[:2]
      ...     return float(np.linalg.norm(ef.PrunedAttention(full, keep)(x).data - full(x).data))
      >>> one, both = change(1, [1, 2]), change(1, [2])
      >>> bool(np.isclose(both, 2 * one, rtol=1e-6))
      True
      >>> bool(np.isclose(change(-1, [1, 2]), one, rtol=1e-6)), change(-1, [2]) < 1e-12
      (True, True)

   Removing one head has the same effect in both cases, but removing both costs twice as much in
   the first and nothing in the second. A one-at-a-time measure cannot tell them apart, so the
   importances should be computed again after each few removals.

8. DistilBERT: why 40% and not 50%
----------------------------------

From :doc:`/api/gallery/efficiency/distillation/plot_30_distilbert`.
BERT-base has 12 layers of width 768 (hidden layer 3072), a vocabulary of 30522 and 512
positions. Halving the layers removes half of the layers' parameters. Why is the model only
40% smaller?

.. dropdown:: Solution

   The embeddings are kept whole. A layer has four :math:`d \times d` attention matrices, two
   MLP matrices and two layer norms, with biases:

   .. doctest::

      >>> d, h = 768, 3072
      >>> layer = 4 * (d * d + d) + (d * h + h) + (h * d + d) + 2 * 2 * d
      >>> embeddings = (30522 + 512) * d
      >>> bert, distilled = (embeddings + n * layer for n in (12, 6))
      >>> print(f"{bert / 1e6:.1f} {distilled / 1e6:.1f} million, {1 - distilled / bert:.0%} smaller")
      108.9 66.4 million, 39% smaller
      >>> print(f"embeddings: {embeddings / bert:.0%} of BERT, {embeddings / distilled:.0%} of the student")
      embeddings: 22% of BERT, 36% of the student

   Removing more layers pays less and less: with no layer at all the model would still be 22% of
   its size.

9. Prefix tuning: a fading share of the attention
-------------------------------------------------

From :doc:`/api/gallery/efficiency/adaptation/plot_24_prefix_tuning`.
Suppose every score is equal. What share of a token's attention goes to a prefix of length
:math:`L` at position :math:`t`? By how much must the prefix scores exceed the others to
hold half of the attention at :math:`t = 1000` with :math:`L = 10`?

.. dropdown:: Solution

   Token :math:`t` sees :math:`L + t` keys, so the share is :math:`L / (L + t)`. With prefix scores
   higher by :math:`\delta` it is :math:`L e^\delta / (L e^\delta + t)`, which is one half at
   :math:`\delta = \log(t / L)`.

   .. doctest::

      >>> def share(t, L=10, delta=0.0):
      ...     z = np.exp(np.concatenate([np.full(L, delta), np.zeros(t)]))
      ...     return float(z[:L].sum() / z.sum())
      >>> [round(share(t), 3) for t in (1, 10, 100, 1000)]
      [0.909, 0.5, 0.091, 0.01]
      >>> round(float(np.log(1000 / 10)), 2)
      4.61
      >>> bool(np.isclose(share(1000, delta=np.log(100)), 0.5))
      True

   The advantage needed grows only as the logarithm of the context, so trained keys can keep a
   short prefix in control of a long text.

10. Switch Transformers: the auxiliary loss at :math:`P = f`
------------------------------------------------------------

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

11. LLM.int8(): the float share of the product
----------------------------------------------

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

12. FlashAttention: the SRAM size
---------------------------------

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

13. Orca: what static batching wastes
-------------------------------------

From :doc:`/api/gallery/efficiency/serving/plot_25_orca`.
Output lengths are uniform on 8 to 128. What fraction of the slots does static batching
waste on average in batches of 1, 2, 4, 8, 16 and 32, and what is the limit?

.. dropdown:: Solution

   A batch of :math:`n` holds its :math:`n` slots for :math:`\max_i o_i` steps, so over many batches
   the waste is :math:`1 - E[o] / E[\max_i o_i]`. The maximum has distribution function
   :math:`F(o)^n`:

   .. doctest::

      >>> o = np.arange(8, 129)
      >>> cdf = np.arange(1, 122) / 121
      >>> for n in (1, 2, 4, 8, 16, 32):
      ...     longest = float((o * np.diff(np.concatenate([[0], cdf**n]))).sum())
      ...     print(n, round(1 - float(o.mean()) / longest, 3))
      1 0.0
      2 0.229
      4 0.348
      8 0.409
      16 0.44
      32 0.455

   The limit is :math:`1 - 68/128 = 0.469`. Most of the loss is there with batches of 8. Output
   lengths with a longer tail waste more, since the mean moves away from the maximum.

14. SmoothQuant: why one half
-----------------------------

From :doc:`/api/gallery/efficiency/quantization/plot_26_smoothquant`.
Show that :math:`\alpha = 1/2` minimizes :math:`\max(\max|X_{:,j}|/s_j,\; s_j \max|W_{j,:}|)`
for each feature :math:`j`. What is the minimum?

.. dropdown:: Solution

   Write :math:`a` and :math:`w` for the two maxima. The product of :math:`a/s` and :math:`s w` is
   :math:`a w` whatever :math:`s` is, so the larger of them is at least :math:`\sqrt{a w}`, with
   equality when they are equal: :math:`s = \sqrt{a / w}`, which is :math:`\alpha = 1/2`.

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> X, W = rng.normal(size=(50, 4)) * [1, 1, 40, 1], rng.normal(size=(4, 3))
      >>> a, w = np.abs(X).max(axis=0), np.abs(W).max(axis=1)
      >>> def worst(s):
      ...     return np.maximum(a / s, s * w)
      >>> best = worst(ef.smooth_scales(a, W, 0.5))
      >>> bool(np.allclose(best, np.sqrt(a * w)))
      True
      >>> all(bool(np.all(worst(ef.smooth_scales(a, W, t)) > best)) for t in (0.0, 0.3, 0.7, 1.0))
      True

   This bounds each feature on its own. The perplexity depends on all of them together and on
   both grids, which is why the sweep in the example has its minimum near 0.6.

15. QLoRA: the NF4 block size
-----------------------------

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

16. Rotations: bits saved on an outlier
---------------------------------------

From :doc:`/api/gallery/efficiency/quantization/plot_27_rotations`.
Take a Gaussian vector of :math:`n` entries and add 100 to one of them. By what factor does
a random Hadamard rotation lower its incoherence for :math:`n = 16, 256` and 4096, and how
many bits is that worth on an absmax grid?

.. dropdown:: Solution

   The outlier gives :math:`\mu \approx \sqrt n` as long as it dominates the norm. The rotation
   spreads it into :math:`n` entries of size :math:`100/\sqrt n`. The grid step is proportional to
   :math:`\mu`, and one bit halves it, so the gain is :math:`\log_2` of the ratio.

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> for n in (16, 256, 4096):
      ...     x = rng.normal(size=n)
      ...     x[0] += 100
      ...     before, after = ef.incoherence(x), ef.incoherence(x @ ef.random_rotation(n))
      ...     print(n, round(before, 1), round(after, 1), f"{np.log2(before / after):.1f} bits")
      16 4.0 1.1 1.9 bits
      256 15.8 1.4 3.5 bits
      4096 53.8 3.0 4.2 bits

   For :math:`n = 4096` the Gaussian part is no longer small beside the spread outlier, and its
   own largest entry sets the scale.

17. RadixAttention: a long chat
-------------------------------

From :doc:`/api/gallery/efficiency/serving/plot_31_radix_attention`.
A chat of :math:`n` turns sends the whole conversation again at each turn, and every turn adds
:math:`m` tokens. What is the best hit rate? How does the number of computed tokens grow with
:math:`n`, with and without the cache?

.. dropdown:: Solution

   Turn :math:`i` sends :math:`i m` tokens, so all turns send :math:`m n (n + 1) / 2`. Only
   :math:`n m` of them are new, and the best hit rate is :math:`1 - 2/(n + 1)`.

   .. doctest::

      >>> m = 20
      >>> for n in (1, 4, 16):
      ...     talk = np.random.default_rng(0).integers(0, 1000, n * m).tolist()
      ...     turns = [talk[: i * m] for i in range(1, n + 1)]
      ...     rate = ef.prefix_hit_rate(turns, capacity=n * m)
      ...     sent = sum(map(len, turns))
      ...     print(n, sent, round(sent * (1 - rate)), bool(np.isclose(rate, 1 - 2 / (n + 1))))
      1 20 20 True
      4 200 80 True
      16 2720 320 True

   The prefill work grows as :math:`n^2` without the cache and as :math:`n` with it.

18. Prefill and decode: how many machines of each
-------------------------------------------------

From :doc:`/api/gallery/efficiency/serving/plot_32_prefill_decode`.
A machine processes a prompt token in 0.1 ms, and decodes up to 50 sequences at once, at
30 ms per step. With prompts of 1100 tokens and answers of 150, how many prefill machines are
needed per decode machine? And with prompts of 4400 tokens?

.. dropdown:: Solution

   In a steady state both groups handle the same number of requests per second. A prefill machine
   finishes one every :math:`0.1 P` ms. A decode machine finishes 50 in the time of one answer,
   150 steps of 30 ms:

   .. doctest::

      >>> decode = 50 / (150 * 0.030)
      >>> for prompt in (1100, 4400):
      ...     prefill = 1 / (prompt * 0.1e-3)
      ...     print(f"{prompt}: {prefill:.1f} and {decode:.1f} requests/s, ratio {decode / prefill:.1f}")
      1100: 9.1 and 11.1 requests/s, ratio 1.2
      4400: 2.3 and 11.1 requests/s, ratio 4.9

   About one to one for the first workload, which is why the even split wins in the example, and
   five to one for the second. A fixed split is right for one mix of lengths only.

19. DeepSeekMoE: counting the combinations
------------------------------------------

From :doc:`/api/gallery/efficiency/experts/plot_33_mixtral_deepseekmoe`.
DeepSeekMoE 16B uses 6 of 64 routed experts and 2 shared ones in each layer. How many
combinations can a token choose from? Cut the same budget into experts four times larger,
without shared ones: how many are left?

.. dropdown:: Solution

   The shared experts are always used and add no choice. The active budget is 8 small experts, or
   2 large ones. The stored budget is 66 small ones, or about 16 large ones:

   .. doctest::

      >>> from math import comb
      >>> comb(64, 6), (6 + 2) / 4, (64 + 2) / 4
      (74974368, 2.0, 16.5)
      >>> comb(16, 2)
      120

   For the same parameters and the same work per token, the finer cut offers about 600,000 times
   as many combinations. The count is an upper limit: training decides how many get used.

20. KIVI: the memory of a cache
-------------------------------

From :doc:`/api/gallery/efficiency/serving/plot_34_kivi`.
Llama 2 7B has 32 layers of width 4096. How much memory does the cache of one sequence of 4096
tokens take in 16-bit numbers? And with KIVI's 2 bits, where each group of 64 numbers also stores
a 16-bit minimum and step?

.. dropdown:: Solution

   Each layer stores a key and a value of 4096 numbers per token. The two 16-bit numbers of a grid,
   shared by 64, add half a bit to each:

   .. doctest::

      >>> numbers = 2 * 32 * 4096 * 4096
      >>> bits = 2 + 2 * 16 / 64
      >>> bits, numbers * 16 / 8 / 2**30, numbers * bits / 8 / 2**20, 16 / bits
      (2.5, 2.0, 320.0, 6.4)

   From 2 GiB to 320 MiB, 6.4 times less and not 8. The tokens still in full precision add a little
   more. Larger groups would save up to half a bit, at the price of wider grids.
