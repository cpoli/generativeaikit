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

16. Hopfield theory: wrong bits at low load
-------------------------------------------

From :doc:`/api/gallery/recurrent/memories/plot_21_hopfield_theory`. At low load the
noise on each neuron has variance close to :math:`\alpha`. What fraction of the bits is
wrong, and how close is that to ``ags_overlap`` at loads 0.05 and 0.1?

.. dropdown:: Solution

   .. doctest::

      >>> from math import erfc, sqrt
      >>> for alpha in (0.05, 0.1):
      ...     simple = erfc(1 / sqrt(2 * alpha)) / 2
      ...     theory = (1 - rc.ags_overlap(alpha)) / 2
      ...     print(alpha, f"{simple:.1e} {theory:.1e}")
      0.05 3.9e-06 3.9e-06
      0.1 7.8e-04 1.0e-03

   The stored pattern pushes each neuron towards its right value with strength 1, and the
   other patterns add Gaussian noise of variance :math:`\alpha`. The bit is wrong when the
   noise is below :math:`-1`, which has probability
   :math:`\tfrac12\operatorname{erfc}(1/\sqrt{2\alpha})`. An overlap of :math:`m` means a
   fraction :math:`(1-m)/2` of wrong bits. At load 0.1 the full theory gives a quarter more
   errors, because the state's correlations with the other patterns amplify the noise. That feedback is what
   ends recall at 0.138, where this simple estimate would still see no limit.

17. Dense memory: signal against noise
--------------------------------------

From :doc:`/api/gallery/recurrent/memories/plot_22_dense_memory`. Starting from a
stored pattern, when is a bit stable, and how many patterns does this allow? Check the
spread of the noise at power 3.

.. dropdown:: Solution

   .. doctest::

      >>> r = np.random.default_rng(0)
      >>> N, P = 64, 1000
      >>> others = r.choice([-1.0, 1.0], size=(20000, N))  # patterns, relative to the state
      >>> bit, rest = others[:, 0], others[:, 1:].sum(axis=1)
      >>> term = (rest + bit) ** 3 - (rest - bit) ** 3
      >>> predicted = 6 * N * np.sqrt(3)
      >>> bool(np.isclose(term.std(), predicted, rtol=0.1))
      True
      >>> signal = N**3 - (N - 2) ** 3
      >>> bool(np.isclose(signal, 6 * N**2, rtol=0.05))
      True
      >>> round(float(signal / (predicted * np.sqrt(P))), 1)  # signal over noise, P patterns
      1.1

   Flipping a bit of the stored pattern changes its own term of the energy by
   :math:`N^n - (N-2)^n \approx 2nN^{n-1}`. Every other pattern contributes about
   :math:`\pm 2n\,o^{n-1}`, where the overlap :math:`o` is nearly Gaussian with variance
   :math:`N`. At power 3 that is :math:`6o^2`, with root mean square :math:`6\sqrt3\,N`, and
   :math:`P` independent terms add up to :math:`6N\sqrt{3P}`. In general the noise grows as
   :math:`\sqrt{P N^{n-1}}`, so the signal wins as long as :math:`P` is a small enough
   multiple of :math:`N^{n-1}`. At :math:`n = 2` that is Hopfield's :math:`P \sim N`. With
   1000 patterns signal and noise are equal, and the example indeed fails there at power 3.

18. RTRL: a linear unit
-----------------------

From :doc:`/api/gallery/recurrent/simple_rnns/plot_23_rtrl`. For :math:`h_t = w h_{t-1} + x_t`,
write the recursion for :math:`s_t = \partial h_t/\partial w` and solve it.

.. dropdown:: Solution

   .. doctest::

      >>> x, w = np.random.default_rng(0).normal(size=20), 0.8
      >>> h = s = 0.0
      >>> for value in x:
      ...     h, s = w * h + value, h + w * s
      >>> closed = sum(k * w ** (k - 1) * x[-1 - k] for k in range(1, 20))
      >>> bool(np.isclose(s, closed, rtol=1e-6))
      True

   Differentiating the update gives :math:`s_t = h_{t-1} + w\,s_{t-1}`: the direct effect of
   the weight now, plus its effect on the past carried forward. The state itself is
   :math:`h_t = \sum_k w^k x_{t-k}`, whose derivative is
   :math:`\sum_k k\,w^{k-1} x_{t-k}`. The recursion has the sum ready at every step
   without storing any :math:`x`.

19. Echo states: a guaranteed rate
----------------------------------

From :doc:`/api/gallery/recurrent/simple_rnns/plot_24_echo_state`. Show that with
largest singular value :math:`\sigma < 1`, two runs on the same input approach each other
at least as fast as :math:`\sigma^t`.

.. dropdown:: Solution

   .. doctest::

      >>> from dataclasses import replace
      >>> r = np.random.default_rng(0)
      >>> res = rc.echo_state_reservoir(1, 50, seed=0)
      >>> res = replace(res, weights=0.9 * res.weights / np.linalg.norm(res.weights, 2))
      >>> drive, start = r.uniform(-1, 1, size=(60, 1)), r.uniform(-1, 1, size=50)
      >>> runs = rc.reservoir_states(res, drive), rc.reservoir_states(res, drive, h0=start)
      >>> gap = np.linalg.norm(runs[0] - runs[1], axis=1)
      >>> bound = 0.9 ** np.arange(1, 61) * np.linalg.norm(start)
      >>> bool(np.all(gap <= bound))
      True

   The slope of tanh is at most 1, so
   :math:`\lVert h_t - h'_t \rVert \le \lVert (h_{t-1} - h'_{t-1}) W \rVert
   \le \sigma \lVert h_{t-1} - h'_{t-1} \rVert`, and the input cancels. This is a sufficient
   condition. Scaling the spectral radius below 1 is weaker, since the radius is never larger
   than :math:`\sigma`, and is what people use in practice.

20. Orthogonal weights: the tanh still shrinks
----------------------------------------------

From :doc:`/api/gallery/recurrent/simple_rnns/plot_25_identity_rnn`. With
an orthogonal :math:`W_h` and every hidden unit at 0.3, how fast does the Jacobian product
vanish?

.. dropdown:: Solution

   .. doctest::

      >>> W = np.linalg.qr(np.random.default_rng(0).normal(size=(8, 8)))[0]
      >>> flow = rc.jacobian_norms(W, np.full((101, 8), 0.3))
      >>> bool(np.allclose(flow.norms, 0.91**flow.lags, rtol=1e-6))
      True
      >>> print(f"{flow.norms[-1]:.0e}")
      8e-05

   Each step multiplies by :math:`\operatorname{diag}(1 - h^2) = 0.91\,I` and by a matrix that
   keeps lengths, so the norm is :math:`0.91^k`: about :math:`8 \times 10^{-5}` after 100
   steps. The orthogonal matrix only removes one of the two causes. That is why Le, Jaitly
   and Hinton used a ReLU, whose slope is exactly 1 for every active unit.

21. Bidirectional networks: reading the answer
----------------------------------------------

From :doc:`/api/gallery/recurrent/gated_rnns/plot_26_bidirectional`. Train
one to predict the next token of random bits. What loss does it reach, and why?

.. dropdown:: Solution

   .. doctest::

      >>> from generativeaikit import neural as nn
      >>> def train(model):
      ...     opt = nn.Adam(model.parameters(), lr=0.02)
      ...     for step in range(200):
      ...         x = np.random.default_rng(step).integers(0, 2, size=(32, 12))
      ...         y = np.full_like(x, -1)  # the last position has no next token
      ...         y[:, :-1] = x[:, 1:]
      ...         loss = nn.cross_entropy(model(x), y, ignore_index=-1)
      ...         opt.zero_grad()
      ...         loss.backward()
      ...         opt.step()
      ...     return loss.item()
      >>> both = train(rc.BidirectionalNet(2, 8, kind="lstm", n_out=2, seed=0))
      >>> forward = train(rc.RecurrentNet(2, 8, kind="lstm", n_out=2, seed=0))
      >>> both < 0.01, forward > 0.68
      (True, True)

   Random bits cannot be predicted, so an honest model stays at :math:`\ln 2 \approx 0.693`.
   The bidirectional network reaches almost zero because its backward state at step
   :math:`t` has already read :math:`x_{t+1}`: it copies the answer and predicts nothing. When
   generating text the future does not exist, and the network has nothing to copy. ELMo
   trained its two directions as two separate language models for this reason, and BERT hides
   the words it has to predict.

22. Forget gate: where the cell settles
---------------------------------------

From :doc:`/api/gallery/recurrent/gated_rnns/plot_27_forget_gate`. With a
constant forget gate :math:`f` and a constant write :math:`w`, find the value the cell
settles at and how long the 1997 cell takes to pass it.

.. dropdown:: Solution

   .. doctest::

      >>> f, w = 0.875, 0.5
      >>> gated, added, passed = 0.0, 0.0, None
      >>> for t in range(1, 401):
      ...     gated, added = f * gated + w, added + w
      ...     if passed is None and added > w / (1 - f):
      ...         passed = t
      >>> bool(np.isclose(gated, w / (1 - f), rtol=1e-6)), passed
      (True, 9)

   The fixed point of :math:`c = fc + w` is :math:`c = w/(1-f)`, here 4. Without the gate
   :math:`c_t = tw`, which passes that value as soon as :math:`t > 1/(1-f) = 8` steps and then
   keeps growing. So :math:`1/(1-f)` is the length of the gated cell's memory in steps, and
   the 1997 cell has no such length: everything it ever wrote is still there.
