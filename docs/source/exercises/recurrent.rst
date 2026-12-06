Exercises: generativeaikit.recurrent
====================================

.. include:: /_generated/nav/recurrent.rst

Each problem comes from the exercise at the end of a gallery example. Try it in the
example's notebook first, then open the solution. Every solution is run by the
documentation build's doctests, so its code is known to work.

The solutions share this setup:

.. doctest::

   >>> rc = generativeaikit.recurrent
   >>> rng = np.random.default_rng(0)
   >>> q, k = rng.normal(size=(6, 3)), rng.normal(size=(6, 3))
   >>> v = rng.normal(size=(6, 2))

1. Elman: the floor on consonant loss
-------------------------------------

From :doc:`/api/gallery/recurrent/simple_rnns/plot_02_elman`. If the three words are
equally likely, what is the smallest possible loss on a word-initial consonant, and
on the vowels?

.. dropdown:: Solution

   .. doctest::

      >>> round(float(-np.log(1 / 3)), 2)
      1.1

   The consonant that starts a word is independent of everything before it, so the
   best predictor puts probability 1/3 on each of ``b``, ``d`` and ``g`` and pays
   :math:`\ln 3` nats. Once the consonant is seen, every vowel and the word's length
   are fixed, so a perfect predictor pays nothing. The trained network's consonant
   loss of 1.10 is at the floor; its vowel loss is near zero.

2. Vanishing gradients: the linear bound
----------------------------------------

From :doc:`/api/gallery/recurrent/simple_rnns/plot_05_vanishing_gradients`. For a
linear RNN, :math:`\partial h_T / \partial h_{T-\ell} = (W_h^\top)^\ell`. Show the
norm is at most :math:`\lVert W_h\rVert_2^\ell`, with equality for a symmetric
matrix, where the spectral norm is the spectral radius.

.. dropdown:: Solution

   .. doctest::

      >>> A = rng.normal(size=(8, 8)) / 3
      >>> W = (A + A.T) / 2
      >>> norms = [np.linalg.norm(np.linalg.matrix_power(A, l), 2) for l in (5, 20)]
      >>> bounds = [np.linalg.norm(A, 2) ** l for l in (5, 20)]
      >>> bool(all(n <= b for n, b in zip(norms, bounds)))
      True
      >>> rho = max(abs(np.linalg.eigvalsh(W)))
      >>> bool(np.allclose(np.linalg.norm(np.linalg.matrix_power(W, 20), 2), rho**20))
      True

   Submultiplicativity gives the bound for any matrix. A symmetric matrix is
   diagonalized by an orthogonal matrix, so :math:`W^\ell` has eigenvalues
   :math:`\lambda_i^\ell` and its norm is exactly :math:`\rho^\ell`. With
   :math:`\rho < 1` the gradient vanishes exponentially, with :math:`\rho > 1` it
   explodes.

3. LSTM: what the forget gate keeps
-----------------------------------

From :doc:`/api/gallery/recurrent/gated_rnns/plot_06_lstm`. With the input gate
closed, how much of the cell survives 50 steps with a forget gate of
:math:`\sigma(5)`?

.. dropdown:: Solution

   .. doctest::

      >>> f = 1 / (1 + np.exp(-5.0))
      >>> c = 1.0
      >>> for _ in range(50):
      ...     c = f * c + 0.0  # c_t = f c_{t-1} + i g with i = 0
      >>> round(float(f), 4), round(float(c), 3), bool(abs(c - f**50) < 1e-10)
      (0.9933, 0.715, True)

   With :math:`i_t = 0` the update is :math:`c_t = f_t \odot c_{t-1}`, so
   :math:`c_T = (\prod_t f_t) \odot c_0`. A forget gate of 0.9933 keeps 71% of the
   cell after 50 steps, and :math:`\partial c_T / \partial c_0` is the same product:
   the gradient survives too. The default bias of 1 gives :math:`\sigma(1)^{50}
   \approx 10^{-7}`.

4. GRU: a saturated update gate copies the state
------------------------------------------------

From :doc:`/api/gallery/recurrent/gated_rnns/plot_08_gru`. Show that with
:math:`z_t = 1` the Jacobian :math:`\partial h_t / \partial h_{t-1}` is the
identity.

.. dropdown:: Solution

   .. doctest::

      >>> H = 4
      >>> U, Wx = rng.normal(size=(H, H)), rng.normal(size=(H, H))
      >>> x, r = rng.normal(size=H), np.full(H, 0.5)
      >>> def step(h, z):
      ...     return z * h + (1 - z) * np.tanh(Wx @ x + U @ (r * h))
      >>> h0, eps = rng.normal(size=H), 1e-6
      >>> J = np.stack([(step(h0 + eps * e, 1.0) - step(h0 - eps * e, 1.0)) / (2 * eps)
      ...               for e in np.eye(H)], axis=1)
      >>> bool(np.allclose(J, np.eye(H)))
      True

   With :math:`z_t = 1` the candidate is multiplied by zero and
   :math:`h_t = h_{t-1}`. In general the Jacobian is
   :math:`\operatorname{diag}(z_t) + \operatorname{diag}(1 - z_t)\,\partial\tilde h_t /
   \partial h_{t-1}`, so an update gate near one gives the GRU the same additive
   path as the LSTM cell.

5. Sequence to sequence: what reversal changes
----------------------------------------------

From :doc:`/api/gallery/recurrent/gated_rnns/plot_09_seq2seq`. Measure the distance
in steps between each target token and its source token, with and without
reversal.

.. dropdown:: Solution

   .. doctest::

      >>> L = 8
      >>> j = np.arange(L)  # target j is produced at step L + j
      >>> in_order = (L + j) - j  # source j is read at step j
      >>> reversed_ = (L + j) - (L - 1 - j)  # source j is read at step L - 1 - j
      >>> in_order.mean(), reversed_.mean(), in_order.min(), reversed_.min()
      (np.float64(8.0), np.float64(8.0), np.int64(8), np.int64(1))

   The mean distance is :math:`L` either way. Reversal makes the first target token
   one step from its source and the last one :math:`2L - 1` steps away. The short
   dependencies are learned first and then help the long ones, which is why the
   reversed model's accuracy is highest at the first positions.

6. Fast weights: scale is not confidence
----------------------------------------

From :doc:`/api/gallery/recurrent/memories/plot_04_fast_weights`. Show that doubling
every key and query multiplies every read by 4.

.. dropdown:: Solution

   .. doctest::

      >>> base = rc.fast_weights(k, k, v).outputs
      >>> bool(np.allclose(rc.fast_weights(2 * k, 2 * k, v).outputs, 4 * base))
      True

   The read is :math:`y_t = \sum_{i \le t} v_i\, k_i^\top q_t`, bilinear in keys and
   queries. The additive memory has no normalizer, so a larger key looks like a
   stronger memory although the same pairs were stored. Linear attention divides by
   :math:`\phi(q_t) z_t^\top` for this reason.

7. Linear attention without normalization is a fast weight memory
-----------------------------------------------------------------

From :doc:`/api/gallery/recurrent/linear_memories/plot_10_linear_attention`.

.. dropdown:: Solution

   .. doctest::

      >>> la = rc.linear_attention_parallel(q, k, v, feature="identity", normalize=False)
      >>> bool(np.allclose(la, rc.fast_weights(q, k, v).outputs))
      True

   With :math:`\phi(x) = x` and no denominator, :math:`(QK^\top \odot M)V` is
   :math:`\sum_{i \le t} (q_t k_i^\top) v_i`, which is exactly the read of the fast
   weight matrix :math:`\sum_i k_i^\top v_i`.

8. Modern Hopfield: the metastable state
----------------------------------------

From :doc:`/api/gallery/recurrent/memories/plot_11_modern_hopfield`. With
:math:`\beta = 0.01`, where does one update send a noisy cue?

.. dropdown:: Solution

   .. doctest::

      >>> N = 32
      >>> X = rc.key_embeddings(64, N, seed=0) * np.sqrt(N)
      >>> xi = X[5] + 0.5 * np.random.default_rng(1).normal(size=N)
      >>> new = rc.modern_update(X, xi, beta=0.01)
      >>> bool(np.linalg.norm(new - X.mean(0)) < np.linalg.norm(new - X[5]))
      True

   The update is :math:`X^\top \operatorname{softmax}(\beta X \xi)`. As
   :math:`\beta \to 0` the softmax becomes uniform and the update returns the mean of
   all the patterns, a fixed point that stores nothing. Retrieval of a single
   pattern needs :math:`\beta` large enough that one similarity dominates.

9. Delta rule: a partial overwrite
----------------------------------

From :doc:`/api/gallery/recurrent/linear_memories/plot_12_delta_rule`. Write
:math:`(k, v_1)` and then :math:`(k, v_2)` three times with :math:`\beta = 0.5`.

.. dropdown:: Solution

   .. doctest::

      >>> key = np.array([[1.0, 0.0, 0.0]])
      >>> v1, v2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
      >>> K = np.repeat(key, 4, axis=0)
      >>> res = rc.delta_rule_recurrent(K, K, np.stack([v1, v2, v2, v2]),
      ...                               beta=np.array([1.0, 0.5, 0.5, 0.5]))
      >>> err = np.linalg.norm(res.outputs[1:] - v2, axis=1)
      >>> np.round(err / np.linalg.norm(v1 - v2), 4)
      array([0.5  , 0.25 , 0.125])

   For a unit key the read after a write is :math:`kS_t = kS_{t-1} + \beta(v - kS_{t-1})`,
   so the error :math:`v - kS_t` is multiplied by :math:`1 - \beta` at each write.
   :math:`\beta = 1` overwrites in one step; smaller :math:`\beta` averages old and
   new values.

10. RWKV: no decay is softmax attention
---------------------------------------

From :doc:`/api/gallery/recurrent/linear_memories/plot_14_rwkv`.

.. dropdown:: Solution

   .. doctest::

      >>> kk, vv = k[:, :1], v[:, :1]
      >>> wkv = rc.wkv_parallel(kk, vv, np.zeros(1), np.zeros(1))
      >>> t = 4
      >>> p = np.exp(kk[: t + 1, 0]) / np.exp(kk[: t + 1, 0]).sum()
      >>> bool(abs(wkv[t, 0] - p @ vv[: t + 1, 0]) < 1e-10)
      True

   With :math:`w = u = 0` the weight of token :math:`i` at step :math:`t` is
   :math:`e^{k_i}`, normalized over :math:`i \le t`: softmax attention with scores
   :math:`k_i`, as if every query were the same. The decay :math:`w` then makes the
   scores fall with distance, and the query is replaced by a receptance gate.

11. RetNet: no decay is linear attention
----------------------------------------

From :doc:`/api/gallery/recurrent/linear_memories/plot_15_retnet`.

.. dropdown:: Solution

   .. doctest::

      >>> ret = rc.retention_parallel(q, k, v, gamma=1.0)
      >>> la = rc.linear_attention_parallel(q, k, v, feature="identity", normalize=False)
      >>> bool(np.allclose(ret, la))
      True

   With :math:`\gamma = 1` the decay mask :math:`D` is the causal mask of ones, and
   :math:`(QK^\top \odot D)V` is unnormalized linear attention. Retention is linear
   attention with a forgetting factor.

12. DeltaNet: a delta step is a projection
------------------------------------------

From :doc:`/api/gallery/recurrent/linear_memories/plot_18_deltanet`.

.. dropdown:: Solution

   .. doctest::

      >>> u = rng.normal(size=(1, 3))
      >>> u = u / np.linalg.norm(u)
      >>> P = np.eye(3) - u.T @ u
      >>> bool(np.allclose(P @ P, P)), bool(np.allclose(P @ u.T, 0))
      (True, True)

   With :math:`\beta = 1` the update is
   :math:`S_t = (I - k^\top k) S_{t-1} + k^\top v`. For a unit key,
   :math:`I - k^\top k` removes the component of the state along :math:`k` and
   keeps the rest: it is the orthogonal projection onto the plane perpendicular to
   :math:`k`, and projecting twice is the same as projecting once. The chunked
   algorithm multiplies a chunk of these factors in WY form.

13. EFLA: the delta rule is the first-order term
------------------------------------------------

From :doc:`/api/gallery/recurrent/linear_memories/plot_20_efla`.

.. dropdown:: Solution

   .. doctest::

      >>> key = k[:1]
      >>> lam = float(key[0] @ key[0])
      >>> def residual(beta):
      ...     return float(rc.efla_rate(key, beta)[0]) - beta + 0.5 * beta**2 * lam
      >>> ratio = residual(1e-2) / residual(1e-3)
      >>> bool(900 < ratio < 1100)
      True

   :math:`\alpha = (1 - e^{-\beta\lambda})/\lambda = \beta - \tfrac12\beta^2\lambda
   + \tfrac16\beta^3\lambda^2 - \dots`. The residual after two terms shrinks by
   :math:`10^3` when :math:`\beta` shrinks by 10, as a :math:`\beta^3` term must.
   The delta rule keeps only the first term, which is why the two agree for small
   steps and part ways when :math:`\beta\lambda` is large.

14. S4: the zero-order hold
---------------------------

From :doc:`/api/gallery/recurrent/state_spaces/plot_13_s4`.

.. dropdown:: Solution

   .. doctest::

      >>> a, b, dt = np.array([-1.0, -10.0]), np.array([1.0, 2.0]), 0.1
      >>> Abar, bbar = rc.discretize_zoh_diagonal(a, b, dt)  # Abar is a diagonal matrix
      >>> abar = np.diag(Abar)
      >>> bool(np.allclose(abar, np.exp(dt * a))), bool(np.allclose(bbar, (abar - 1) * b / a))
      (True, True)

   Holding the input constant over a step, :math:`h(t + \Delta) = e^{\Delta a} h(t) +
   \int_0^\Delta e^{sa}\,ds\; b\,u`, and the integral is
   :math:`(e^{\Delta a} - 1)/a`. Mamba simplifies :math:`\bar b` to
   :math:`\Delta b`, its first-order term.

15. Mamba-2: the final state from the mask
------------------------------------------

From :doc:`/api/gallery/recurrent/state_spaces/plot_17_mamba2`.

.. dropdown:: Solution

   .. doctest::

      >>> x = rng.normal(size=(5, 2))
      >>> a = rng.uniform(0.5, 1.0, size=5)
      >>> B, C = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
      >>> L = rc.segsum_mask(a)
      >>> state = sum(L[-1, s] * np.outer(B[s], x[s]) for s in range(5))
      >>> bool(np.allclose(rc.ssd_recurrent(x, a, B, C).state, state))
      True

   Unrolling :math:`h_t = a_t h_{t-1} + B_t^\top x_t` gives
   :math:`h_{T-1} = \sum_s (a_{s+1}\cdots a_{T-1}) B_s^\top x_s`, and the product of
   decays is the last row of the mask :math:`L`. The quadratic form reads this
   state at every step at once; the chunked form passes it between chunks.
