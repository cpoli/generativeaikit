Exercises: generativeaikit.decoding
===================================

.. include:: /_generated/nav/decoding.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build, so its code is known to work. The problems
follow the numbers of the examples; the breakthroughs behind them are on
:doc:`the history page </history/decoding_breakthroughs>`.

.. testsetup:: *

   dec = generativeaikit.decoding
   softmax = lambda x: np.exp(x - np.logaddexp.reduce(x))

1. Gumbel-max: the distribution of the maximum
----------------------------------------------

From :doc:`/api/gallery/decoding/sampling/plot_01_gumbel_max`.
Show that :math:`\max_i (\ell_i + G_i)` is itself Gumbel with location
:math:`\log \sum_i e^{\ell_i}`, and check its mean against
``logsumexp(logits) + 0.5772``.

.. dropdown:: Solution

   For a standard Gumbel, :math:`P(G \le g) = \exp(-e^{-g})`, so

   .. math::

      P\Big(\max_i (\ell_i + G_i) \le g\Big) = \prod_i \exp\big(-e^{\ell_i - g}\big)
      = \exp\Big(-e^{-(g - \log \sum_i e^{\ell_i})}\Big),

   a Gumbel with location :math:`\log \sum_i e^{\ell_i}`, whose mean adds the
   Euler-Mascheroni constant :math:`0.5772`.

   .. doctest::

      >>> logits = np.log([0.5, 0.3, 0.15, 0.05])
      >>> rng = np.random.default_rng(0)
      >>> m = [np.max(logits + rng.gumbel(size=4)) for _ in range(20000)]
      >>> round(float(np.mean(m)), 2), round(float(np.logaddexp.reduce(logits)) + 0.5772, 2)
      (0.58, 0.58)

2. Top-k: the kept tokens are renormalised
------------------------------------------

From :doc:`/api/gallery/decoding/sampling/plot_02_top_k`.
Sample 2000 tokens from ``top_k_filter(logits, 3)`` and use
:func:`~generativeaikit.decoding.chi_square_test` to show the kept tokens follow the
renormalised distribution.

.. dropdown:: Solution

   .. doctest::

      >>> logits = np.log([0.4, 0.25, 0.15, 0.1, 0.06, 0.04])
      >>> kept = dec.top_k_filter(logits, 3)
      >>> rng = np.random.default_rng(0)
      >>> samples = np.array([dec.sample_categorical(kept, rng) for _ in range(2000)])
      >>> test = dec.chi_square_test(samples, softmax(kept))
      >>> test.observed.tolist()
      [1007.0, 602.0, 391.0, 0.0, 0.0, 0.0]
      >>> test.dof, round(test.p_value, 2)
      (2, 0.45)

   The three kept tokens have probabilities :math:`0.4/0.8`, :math:`0.25/0.8`
   and :math:`0.15/0.8`, and the test only counts the cells with nonzero
   expectation, so it has two degrees of freedom. A p-value of 0.45 gives no
   reason to doubt the sampler.

3. Viterbi: the cost of exact search
------------------------------------

From :doc:`/api/gallery/decoding/search/plot_06_viterbi`.
Count the operations Viterbi performs on :math:`T` rolls with :math:`S`
states and compare with brute force for :math:`T = 300`.

.. dropdown:: Solution

   Each of the :math:`T` steps maximises over :math:`S` predecessors for each
   of :math:`S` states, so Viterbi costs :math:`T S^2` additions. Brute force
   scores all :math:`S^T` paths, each in :math:`T` steps.

   .. doctest::

      >>> T, S = 300, 2
      >>> T * S**2, f"{float(T * S**T):.1e}"
      (1200, '6.1e+92')

   Switching dice more often makes the hidden state harder to infer from a
   short run of sixes, so the accuracy falls towards that of always guessing
   "fair".

4. Beam search: greedy misses, width 2 finds it
-----------------------------------------------

From :doc:`/api/gallery/decoding/search/plot_07_beam_search`.
Construct a two-step Markov model where greedy decoding misses the best
sequence but a beam of width 2 finds it.

.. dropdown:: Solution

   Make the most likely first token lead to a flat second step, and the
   second most likely one lead to a certain second step.

   .. doctest::

      >>> lm = dec.MarkovLM(
      ...     np.array([0.6, 0.4, 0.0]),
      ...     np.array([[0.4, 0.3, 0.3], [0.0, 0.0, 1.0], [1 / 3, 1 / 3, 1 / 3]]),
      ... )
      >>> score = dec.lm_scorer(lm, np.array([], dtype=np.int64))
      >>> for width in (1, 2):
      ...     res = dec.beam_search(score, width, 2)
      ...     print(width, res.sequences[0].tolist(), round(float(np.exp(res.log_probs[0])), 2))
      1 [0, 0] 0.24
      2 [1, 2] 0.4

   Greedy takes token 0 (0.6) and then at best 0.4, so 0.24. The beam also
   keeps token 1 (0.4), whose certain continuation gives 0.4.

5. GNMT: when the length penalty breaks a tie
---------------------------------------------

From :doc:`/api/gallery/decoding/search/plot_08_length_penalty`.
Find the :math:`\alpha` at which two finished hypotheses, with log
probabilities :math:`-6` at length 4 and :math:`-9` at length 10, tie.

.. dropdown:: Solution

   The tie is :math:`-6 \cdot 6^\alpha / 9^\alpha = -9 \cdot 6^\alpha / 15^\alpha`,
   so :math:`(15/9)^\alpha = 9/6` and
   :math:`\alpha = \log 1.5 / \log(5/3) \approx 0.794`. Above it the longer
   hypothesis wins.

   .. doctest::

      >>> alpha = np.log(1.5) / np.log(15 / 9)
      >>> round(float(alpha), 3)
      0.794
      >>> bool(abs(-6 / dec.length_penalty(4, alpha) + 9 / dec.length_penalty(10, alpha)) < 1e-10)
      True

6. Speculative sampling: why the output is exact
------------------------------------------------

From :doc:`/api/gallery/decoding/fast/plot_10_speculative`.
Show that :math:`\min(1, p/q)\,q + \max(0, p - q) = p` token by token, and
that the acceptance rate is :math:`\sum_x \min(p(x), q(x))`.

.. dropdown:: Solution

   Token :math:`x` is emitted either as an accepted draft, with probability
   :math:`q(x) \min(1, p(x)/q(x)) = \min(p(x), q(x))`, or after a rejection
   from the residual. The rejection probability is
   :math:`1 - \sum_x \min(p, q) = \sum_x \max(0, p - q)`, which cancels the
   residual's normaliser, and :math:`\min(p, q) + \max(0, p - q) = p`. Summing
   the first term over :math:`x` gives the acceptance rate.

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> p, q = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))
      >>> bool(np.allclose(np.minimum(1, p / q) * q + np.maximum(0, p - q), p))
      True
      >>> round(float(np.minimum(p, q).sum()), 3)
      0.445

7. Medusa: the size of the candidate tree
-----------------------------------------

From :doc:`/api/gallery/decoding/fast/plot_12_medusa`.
Count the candidate continuations for :math:`k` heads with ``top``
candidates each, and compare with the tokens accepted per call.

.. dropdown:: Solution

   Every head contributes one of its ``top`` candidates, so the Cartesian
   product holds :math:`\text{top}^k` paths, each of length :math:`k`.

   .. doctest::

      >>> [top**2 for top in (1, 2, 3)]
      [1, 4, 9]

   With two heads the example accepts 1.78, 2.28 and 2.67 tokens per call: a
   ninefold larger tree adds less than one token, because the lower-ranked
   candidates of the later heads are rarely right. Medusa therefore prunes
   the tree to the most likely paths.

8. Contrastive decoding: the two limits of alpha
------------------------------------------------

From :doc:`/api/gallery/decoding/control/plot_13_contrastive`.
Show that :math:`\alpha = 1` gives greedy decoding, and explain why
:math:`\alpha \to 0` lets in implausible tokens.

.. dropdown:: Solution

   With :math:`\alpha = 1` only tokens with :math:`p_{\text{exp}}(x) \ge
   \max_y p_{\text{exp}}(y)` survive, which is the expert's arg max alone.

   .. doctest::

      >>> rng = np.random.default_rng(1)
      >>> expert, amateur = rng.normal(size=6), rng.normal(size=6)
      >>> s = dec.contrastive_logits(expert, amateur, 1.0)
      >>> int(np.isfinite(s).sum()), int(np.argmax(s)) == int(np.argmax(expert))
      (1, True)

   As :math:`\alpha \to 0` every token is plausible, and a token both models
   find nearly impossible can still have the largest ratio
   :math:`p_{\text{exp}} / p_{\text{ama}}`.

9. Classifier-free guidance as a geometric mixture
--------------------------------------------------

From :doc:`/api/gallery/decoding/control/plot_14_cfg`.
Show that the CFG logits at scale :math:`s` are those of the distribution
proportional to :math:`p(x \mid c)^s\, p(x)^{1 - s}`, and that :math:`s = 0`
gives the unconditional model.

.. dropdown:: Solution

   :math:`\log p(x) + s(\log p(x \mid c) - \log p(x)) = s \log p(x \mid c) +
   (1 - s) \log p(x)`, and the softmax removes the normaliser. At
   :math:`s = 0` only :math:`\log p(x)` remains.

   .. doctest::

      >>> rng = np.random.default_rng(2)
      >>> cond, uncond = np.log(rng.dirichlet(np.ones(5))), np.log(rng.dirichlet(np.ones(5)))
      >>> bool(np.allclose(softmax(dec.cfg_logits(cond, uncond, 2.0)), softmax(2 * cond - uncond)))
      True
      >>> bool(np.allclose(softmax(dec.cfg_logits(cond, uncond, 0.0)), softmax(uncond)))
      True

10. Watermark: how many tokens to detect
----------------------------------------

From :doc:`/api/gallery/decoding/control/plot_15_watermark`.
How many tokens does a watermark with green probability 0.75 per token need
for an expected :math:`z` of 4 at :math:`\gamma = 0.5`?

.. dropdown:: Solution

   The expected green count is :math:`0.75\,T`, so

   .. math::

      z = \frac{(0.75 - 0.5) T}{\sqrt{T \cdot 0.25}} = 0.5 \sqrt{T} = 4
      \quad \Longrightarrow \quad T = 64.

   .. doctest::

      >>> T = 64
      >>> float((0.75 * T - 0.5 * T) / np.sqrt(T * 0.5 * 0.5))
      4.0

   Halving the per-token advantage to 0.625 quadruples the length to 256.

11. Grammar constraints: a signed integer
-----------------------------------------

From :doc:`/api/gallery/decoding/control/plot_16_grammar`.
Write a regular expression for a signed integer with no leading zeros and
list the tokens allowed in its start state.

.. dropdown:: Solution

   ``-?(0|[1-9][0-9]*)`` still accepts ``-0``. Putting the sign only on the
   nonzero branch excludes it.

   .. doctest::

      >>> chars = "0123456789-"
      >>> fsm = dec.compile_regex("0|-?[1-9][0-9]*", chars)
      >>> [fsm.accepts(s) for s in ("0", "-0", "007", "-120")]
      [True, False, False, True]
      >>> index = dec.token_index(fsm, list(chars))
      >>> "".join(chars[i] for i in np.flatnonzero(index.allowed(0)))
      '0123456789-'
      >>> "".join(chars[i] for i in np.flatnonzero(index.allowed(fsm.walk("0"))))
      ''
      >>> "".join(chars[i] for i in np.flatnonzero(index.allowed(fsm.walk("-"))))
      '123456789'

   Every token is allowed at the start, nothing may follow a lone ``0``, and a
   minus sign must be followed by a nonzero digit.

12. Temperature: the best trade of score for entropy
----------------------------------------------------

From :doc:`/api/gallery/decoding/sampling/plot_17_temperature`.
Show that among all distributions :math:`q`, :math:`p_T` is the one that
maximises :math:`\mathbb{E}_q[\ell] + T\, H(q)`, and that the maximum is
:math:`T \log \sum_x e^{\ell_x / T}`.

.. dropdown:: Solution

   Write :math:`\ell_x = T \log p_T(x) + T \log Z` with
   :math:`Z = \sum_x e^{\ell_x / T}`. Then

   .. math::

      \mathbb{E}_q[\ell] + T H(q) = T \log Z - T \sum_x q(x) \log \frac{q(x)}{p_T(x)}
      = T \log Z - T\, \mathrm{KL}(q \,\|\, p_T),

   and the divergence is zero only at :math:`q = p_T`.

   .. doctest::

      >>> logits, T = np.array([2.0, 1.0, -0.5]), 0.7
      >>> value = lambda q: float(q @ logits - T * q @ np.log(q))
      >>> top = T * np.logaddexp.reduce(logits / T)
      >>> bool(np.isclose(value(softmax(logits / T)), top, rtol=1e-6))
      True
      >>> rng = np.random.default_rng(0)
      >>> bool(max(value(rng.dirichlet(np.ones(3))) for _ in range(1000)) < top)
      True

13. Minimum Bayes risk: a split vote
------------------------------------

From :doc:`/api/gallery/decoding/search/plot_18_minimum_bayes_risk`.
A model says "a b" with probability 0.4, "c d" with 0.3 and "c e" with 0.3.
Which sequence is the mode, and which has the least Bayes risk under word F1?

.. dropdown:: Solution

   The mode is "a b", which shares no word with the others, so its expected F1
   is 0.4. "c d" scores 1 against itself and 0.5 against "c e", hence
   :math:`0.3 + 0.5 \cdot 0.3 = 0.45`, and "c e" scores the same. The two
   sequences that agree on "c" beat the mode.

   .. doctest::

      >>> texts = [np.array([0, 1]), np.array([2, 3]), np.array([2, 4])]
      >>> res = dec.mbr_decode(texts, weights=np.array([0.4, 0.3, 0.3]))
      >>> res.expected_utility.round(2).tolist()
      [0.4, 0.45, 0.45]

14. Posterior decoding: an impossible path
------------------------------------------

From :doc:`/api/gallery/decoding/search/plot_19_forward_backward`.
Posterior decoding may return a path that the model forbids. Build a
three-state example in which it uses a transition of probability zero.

.. dropdown:: Solution

   Let the emissions say nothing and take two steps. State 0 is the likeliest
   start, but never leads to state 2, where both other states go. The posterior
   picks 0 and then 2; Viterbi cannot.

   .. doctest::

      >>> hmm = dec.HMM(
      ...     np.array([0.4, 0.3, 0.3]),
      ...     np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
      ...     np.ones((3, 1)),
      ... )
      >>> obs = np.array([0, 0])
      >>> dec.forward_backward(hmm, obs).probs.round(2).tolist()
      [[0.4, 0.3, 0.3], [0.2, 0.2, 0.6]]
      >>> states = dec.forward_backward(hmm, obs).states
      >>> states.tolist(), float(dec.path_log_prob(hmm, states, obs))
      ([0, 2], -inf)
      >>> bool(dec.path_log_prob(hmm, dec.viterbi(hmm, obs).states, obs) > -np.inf)
      True

15. Repetition penalty: when the leader loses
---------------------------------------------

From :doc:`/api/gallery/decoding/sampling/plot_20_repetition_penalty`.
Token 0 leads token 1 by a gap :math:`g` and both logits are positive. For
which penalties does a used token 0 lose to an unused token 1?

.. dropdown:: Solution

   It loses when :math:`\ell_0 / \theta < \ell_1 = \ell_0 - g`, that is for
   :math:`\theta > \ell_0 / (\ell_0 - g)`. The threshold depends on
   :math:`\ell_0` as well as on the gap: for :math:`g = 1` it is 2 at
   :math:`\ell_0 = 2` but only 1.11 at :math:`\ell_0 = 10`.

   .. doctest::

      >>> used = np.array([0])
      >>> for top in (2.0, 10.0):
      ...     edge, logits = top / (top - 1), np.array([top, top - 1])
      ...     below, above = (dec.repetition_penalty(logits, used, edge + e) for e in (-0.01, 0.01))
      ...     print(round(edge, 2), int(np.argmax(below)), int(np.argmax(above)))
      2.0 0 1
      1.11 0 1

16. Classifier control: counting evaluations
--------------------------------------------

From :doc:`/api/gallery/decoding/control/plot_21_classifier_control`.
With a vocabulary of 50,000 tokens and two classes, how many classifier or
model evaluations does one token cost with FUDGE on all tokens, FUDGE on the
top 200, and GeDi? Check GeDi's count by wrapping the model.

.. dropdown:: Solution

   FUDGE classifies the text once per candidate next token: 50,000, or 200 when
   only the top 200 are kept. A language model scores all next tokens in one
   pass, so GeDi needs one pass per class, 2, whatever the vocabulary. It also
   scores the text so far, which a cache makes free; the code below counts the
   distinct prefixes for the first token.

   .. doctest::

      >>> lm = dec.random_topic_lm(2, 6, seed=0)
      >>> class Counting:
      ...     vocab_size, calls = lm.vocab_size, 0
      ...     def logits(self, prefix):
      ...         self.calls += 1
      ...         return lm.logits(prefix)
      >>> model = Counting()
      >>> gedi = dec.gedi_discriminator(model, [np.array([6]), np.array([7])], 0)
      >>> _ = gedi(np.array([], dtype=int))
      >>> model.calls
      2

17. Distortion-free watermark: certainty hides the mark
-------------------------------------------------------

From :doc:`/api/gallery/decoding/control/plot_22_distortion_free_watermarks`.
Show that the expected Gumbel score per token is
:math:`\psi(1 + 1/p) + 0.5772` for a token chosen with probability :math:`p`,
which is 1 at :math:`p = 1`, its value without a watermark.

.. dropdown:: Solution

   Token :math:`x` wins with :math:`r_x \le r` when :math:`r_x^{1/p}` is the
   largest. Given that it wins, :math:`r_x^{1/p}` is distributed as the maximum
   :math:`U` over all tokens, which is uniform, because
   :math:`\prod_y P(r_y^{1/p_y} \le u) = \prod_y u^{p_y} = u`, and the winner
   is independent of it. So :math:`r_x = U^p`, a Beta(:math:`1/p`, 1) variable, and

   .. math::

      \mathbb{E}[-\log(1 - U^p)] = \psi(1 + 1/p) - \psi(1) .

   For :math:`1/p = n` this is the harmonic number
   :math:`1 + \tfrac12 + \dots + \tfrac1n`.

   .. doctest::

      >>> u = (np.arange(1_000_000) + 0.5) / 1_000_000
      >>> for n in (1, 2, 4):
      ...     score = -np.log1p(-(u ** (1 / n))).mean()
      ...     print(n, round(float(score), 3), round(sum(1 / k for k in range(1, n + 1)), 3))
      1 1.0 1.0
      2 1.5 1.5
      4 2.083 2.083

18. Lookahead: the size of one call
-----------------------------------

From :doc:`/api/gallery/decoding/fast/plot_23_lookahead`.
How many positions does one call evaluate for a window of 8, runs of 4 and 8
candidates? Show that plain Jacobi iteration never needs more calls than
there are tokens.

.. dropdown:: Solution

   The lookahead branch has the next token and 8 guesses, and each candidate run
   has 3 tokens after its first, so at most :math:`1 + 8 + 8 \cdot 3 = 33`
   positions. The next token is computed from accepted text only, so it is always
   right, and every call emits at least one token.

   .. doctest::

      >>> lm = dec.random_markov_lm(8, seed=3, concentration=0.3)
      >>> res = dec.lookahead_decode(lm, np.array([0]), 30, candidates=0)
      >>> bool(res.accepted.min() >= 1), res.n_calls <= 30
      (True, True)

19. EAGLE: tokens per call
--------------------------

From :doc:`/api/gallery/decoding/fast/plot_24_eagle`.
If each drafted token is right with probability :math:`a`, independently, how
many tokens does a call yield on average with :math:`\gamma` drafts? Evaluate
it for :math:`a = 0.7`, :math:`\gamma = 3`.

.. dropdown:: Solution

   The call yields one token of its own plus the drafts before the first error.
   At least :math:`i` drafts survive with probability :math:`a^i`, so

   .. math::

      \mathbb{E}[N] = 1 + \sum_{i=1}^{\gamma} a^i = \frac{1 - a^{\gamma + 1}}{1 - a} .

   .. doctest::

      >>> a, gamma = 0.7, 3
      >>> round((1 - a ** (gamma + 1)) / (1 - a), 3)
      2.533
      >>> rng = np.random.default_rng(0)
      >>> right = rng.random((100_000, gamma)) < a
      >>> n = 1 + np.cumprod(right, axis=1).sum(axis=1)
      >>> bool(abs(n.mean() - 2.533) < 0.02)
      True
