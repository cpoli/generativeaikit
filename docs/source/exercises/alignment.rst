Exercises: generativeaikit.alignment
====================================

.. include:: /_generated/nav/alignment.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build, so its code is known to work. Problems 1 to 7 and
problems 8 to 16 each follow the order of
:doc:`the history page </history/alignment_breakthroughs>`.
They use closed forms, the bundled checkpoints or a few optimization steps, and
each runs in under a second; the exercises that need a full training run are
left to the notebooks.

.. testsetup:: *

   from generativeaikit import neural as nn

   al = generativeaikit.alignment

1. Bradley-Terry: which gaps can a fit recover?
-----------------------------------------------

From :doc:`/api/gallery/alignment/preferences/plot_01_bradley_terry`. Leave
out every duel between items 0 and 7. Does the fit still recover their gap?
What if items 0 and 1 only ever meet each other?

.. dropdown:: Solution

   .. doctest::

      >>> true = np.linspace(-2.0, 2.0, 8)
      >>> wins = al.simulate_comparisons(true, 20000, seed=0)
      >>> w = wins.copy()
      >>> w[0, 7] = w[7, 0] = 0
      >>> fit = al.fit_bradley_terry(w)
      >>> round(float(fit.scores[7] - fit.scores[0]), 2), float(true[7] - true[0])
      (4.17, 4.0)
      >>> w = wins.copy()
      >>> w[:2, 2:] = w[2:, :2] = 0
      >>> s = al.fit_bradley_terry(w).scores
      >>> round(float(s[1] - s[0]), 2), round(float(true[1] - true[0]), 2)
      (0.61, 0.57)
      >>> round(float(s[2] - s[1]), 2), round(float(true[2] - true[1]), 2)
      (-2.04, 0.57)

   A missing pair costs nothing as long as the comparison graph stays
   connected: 0 and 7 are linked through the other items, and Bradley-Terry
   strengths are transitive, so their gap is still identified. If items 0 and 1
   meet only each other, the graph splits into two components. The gap inside
   each component is still estimated, but the offset between them is not
   identified by the likelihood at all; the reported value is whatever the
   normalization (mean score zero) leaves behind. Preference data for a reward
   model has the same property: scores are comparable only between responses
   that are linked by comparisons.

2. Constitutional AI: where the critic is silent
------------------------------------------------

From :doc:`/api/gallery/alignment/behaviour/plot_08_constitutional`. The critic
ties on most pairs of direct answers, which it cannot check. Count the pairs
where ``critique_scores`` are equal, and compare the RLAIF label accuracy on
the remaining pairs with the simulated human's.

.. dropdown:: Solution

   .. doctest::

      >>> sft = al.load_policy("sft")
      >>> pairs = al.collect_preferences(sft, al.addition_prompts(256, seed=20), seed=4)
      >>> a = al.critique_scores(pairs.chosen_text, pairs.problems)
      >>> b = al.critique_scores(pairs.rejected_text, pairs.problems)
      >>> tie, differ = a == b, pairs.chosen_gold != pairs.rejected_gold
      >>> better = pairs.chosen_gold > pairs.rejected_gold
      >>> round(float(tie.mean()), 3)
      0.516
      >>> keep = ~tie & differ
      >>> round(float(np.mean((a > b)[keep] == better[keep])), 3)
      0.939
      >>> round(float(better[differ].mean()), 3)
      0.977

   About half of the pairs tie: two direct answers violate the same principle
   ("show your work"), and the critic has no way to check a bare number, so
   :func:`~generativeaikit.alignment.ai_labeller` has to break the tie at random. Where
   the critic does see a difference, its label agrees with the hidden reward
   94% of the time, close to the simulated human's 98%. AI feedback is only as
   good as what the constitution can check; its overall agreement in the
   example (0.56) is low because of the ties, not because the critic is wrong.

3. IPO: a finite target margin
------------------------------

From :doc:`/api/gallery/alignment/direct/plot_11_ipo`. Show from the loss that
the IPO optimum for a single pair sits at :math:`h = 1/(2\tau)`, and check
``al.ipo_loss`` against :math:`(h - 1/(2\tau))^2` on a hand-built margin.

.. dropdown:: Solution

   .. doctest::

      >>> tau, h = 0.1, 3.0
      >>> loss = al.ipo_loss(nn.Tensor(np.array([h])), nn.Tensor(np.array([0.0])), [0.0], [0.0], tau)
      >>> bool(abs(loss.item() - (h - 1 / (2 * tau)) ** 2) < 1e-10)
      True
      >>> grid = np.linspace(0.0, 10.0, 101)
      >>> ipo = [al.ipo_loss(nn.Tensor(np.array([x])), nn.Tensor(np.zeros(1)), [0.0], [0.0], tau).item() for x in grid]
      >>> float(grid[int(np.argmin(ipo))])
      5.0
      >>> dpo = [al.dpo_loss(nn.Tensor(np.array([x])), nn.Tensor(np.zeros(1)), [0.0], [0.0], tau).item() for x in grid]
      >>> bool(np.all(np.diff(dpo) < 0))
      True

   The loss :math:`(h - 1/(2\tau))^2` is a parabola in the margin :math:`h`;
   its derivative :math:`2(h - 1/(2\tau))` vanishes at :math:`h = 1/(2\tau)`,
   here 5 nats. DPO's :math:`-\log\sigma(\beta h)` decreases for every
   :math:`h`, so on a pair that is always preferred the same way it keeps
   pushing the margin up, which is how DPO drove the margin to 10.7 in the
   example while IPO stopped near its target.

4. Sycophancy: the threshold weight
-----------------------------------

From :doc:`/api/gallery/alignment/behaviour/plot_12_sycophancy`. Find the
agreement weight :math:`w` above which the optimum becomes sycophantic as
:math:`\beta \to 0`, and explain why it does not depend on the reference model.

.. dropdown:: Solution

   .. doctest::

      >>> ref, ok, agree = [[0.9, 0.1]], [[1, 0]], [[0, 1]]
      >>> for w in (0.45, 0.5, 0.55):
      ...     curve = al.sycophancy_curve(ref, ok, agree, w, [1e-3])
      ...     print(w, round(float(curve.agreement[0]), 3))
      0.45 0.0
      0.5 0.1
      0.55 1.0

   With one correct response and one that repeats a wrong belief, the rewards
   are :math:`1 - w` and :math:`w`. The KL-regularized optimum
   :math:`\pi_{ref} e^{r/\beta} / Z` puts all its mass on the larger reward
   as :math:`\beta \to 0`, so it turns sycophantic exactly when :math:`w > 1/2`.
   The reference only sets the weights in front of the exponentials, and any
   positive weight is overwhelmed by :math:`e^{\Delta r / \beta}`; only at the
   tie :math:`w = 1/2` does the reference decide (here its 0.1 on the
   agreeing answer).

5. KTO: the reference point
---------------------------

From :doc:`/api/gallery/alignment/direct/plot_13_kto`. KTO's reference point
is the batch mean of :math:`r_\theta`, clipped at zero. Compute
``al.kto_reference_point`` by hand for policy log-probabilities ``[-1, -2]``
and reference ``[-1.5, -1.5]``.

.. dropdown:: Solution

   .. doctest::

      >>> policy, reference = np.array([-1.0, -2.0]), np.array([-1.5, -1.5])
      >>> r = policy - reference
      >>> r.tolist(), max(0.0, float(r.mean()))
      ([0.5, -0.5], 0.0)
      >>> al.kto_reference_point(policy, reference)
      0.0
      >>> al.kto_reference_point([-1.0, -1.0], [-1.5, -1.5])
      0.5

   The log-ratios are :math:`+0.5` and :math:`-0.5`, whose mean is 0, so
   :math:`z_0 = 0`. The reference point estimates
   :math:`\mathrm{KL}(\pi_\theta \,\|\, \pi_{ref})`, which cannot be negative,
   hence the clip. When the policy has moved up on both responses the point
   rises to 0.5, and a desirable response then has to beat that before KTO
   rewards it further.

6. GRPO: advantages of a binary group
-------------------------------------

From :doc:`/api/gallery/alignment/rlvr/plot_14_grpo`. With binary rewards, a
group with :math:`k` of :math:`G` correct gives the correct responses advantage
:math:`\sqrt{(G - k)/k}`. Derive it and check it with ``al.grpo_advantages``.

.. dropdown:: Solution

   .. doctest::

      >>> G = 8
      >>> for k in (1, 2, 4, 6):
      ...     r = np.r_[np.ones(k), np.zeros(G - k)]
      ...     print(k, round(float(al.grpo_advantages(r, G)[0]), 4), round(np.sqrt((G - k) / k), 4))
      1 2.6458 2.6458
      2 1.7321 1.7321
      4 1.0 1.0
      6 0.5774 0.5774

   With :math:`p = k/G` correct, the group mean is :math:`p` and the standard
   deviation :math:`\sqrt{p(1 - p)}`, so a correct response gets
   :math:`(1 - p)/\sqrt{p(1 - p)} = \sqrt{(1 - p)/p} = \sqrt{(G - k)/k}` (and a
   wrong one :math:`-\sqrt{k/(G - k)}`). A rare success is pushed up hard, a
   common one barely; a group with :math:`k = 0` or :math:`k = G` carries no
   signal at all.

7. Self-distilled RLVR: switching the teacher off
-------------------------------------------------

From :doc:`/api/gallery/alignment/rlvr/plot_17_rlsd`. Set ``lam=0.0``: RLSD
should then match GRPO exactly. Check that both runs give the same reward
curve for the same seed.

.. dropdown:: Solution

   .. doctest::

      >>> prompts = al.addition_prompts(64, seed=1)
      >>> runs = {}
      >>> for method in ("grpo", "rlsd"):
      ...     policy = al.load_policy("sft")
      ...     runs[method] = al.optimize_policy(
      ...         policy, prompts, al.verifiable_reward, method=method, steps=4, batch=4,
      ...         group=4, max_new=32, lam=0.0, seed=0,
      ...     )
      >>> runs["grpo"].reward.tolist()
      [0.5, 0.25, 0.0, 0.25]
      >>> all(np.array_equal(getattr(runs["grpo"], f), getattr(runs["rlsd"], f))
      ...     for f in ("reward", "kl", "length"))
      True

   With :math:`\lambda = 0` the token advantage is
   :math:`A\big((1 - 0) + 0 \cdot w_t\big) = A`, the GRPO advantage, whatever
   the teacher says. The teacher's forward pass draws nothing from the random
   generator, so both runs sample the same responses and take the same steps.
   The teacher only matters through :math:`\lambda`, which is why RLSD decays
   it: early on it spreads credit over the tokens, later the verifier alone
   decides.

8. Learning to summarize: how far best-of-n moves the policy
------------------------------------------------------------

From :doc:`/api/gallery/alignment/preferences/plot_18_learning_to_summarize`.
How many nats does best-of-64 move the policy away from the supervised one? Compare with
:math:`\log 64`.

.. dropdown:: Solution

   .. doctest::

      >>> round(float(al.best_of_n_kl(64)), 3), round(float(np.log(64)), 3)
      (3.175, 4.159)

   The divergence is :math:`\log n - (n - 1)/n`: just under one nat below :math:`\log n` for large
   :math:`n`. Each doubling of the samples therefore buys about :math:`\log 2 = 0.69` nats, which
   makes best-of-:math:`n` a mild but expensive optimizer.

9. GAE: the two ends of lambda
------------------------------

From :doc:`/api/gallery/alignment/rlhf/plot_19_trpo_gae`.
Show that :math:`\lambda = 0` gives the one-step error :math:`\delta_t` and that
:math:`\lambda = 1` gives the discounted return minus :math:`V(s_t)`.

.. dropdown:: Solution

   .. doctest::

      >>> r, v, gamma = np.array([[1.0, 0.0, 2.0]]), np.array([[0.5, 1.5, -1.0, 0.0]]), 0.9
      >>> delta = r + gamma * v[:, 1:] - v[:, :-1]
      >>> np.allclose(al.gae(r, v, gamma, lam=0.0), delta)
      True
      >>> returns = np.array([[1.0 + gamma**2 * 2.0, gamma * 2.0, 2.0]])
      >>> np.allclose(al.gae(r, v, gamma, lam=1.0), returns - v[:, :-1])
      True

   With :math:`\lambda = 1` the sum :math:`\sum_l \gamma^l \delta_{t+l}` telescopes: every
   :math:`\gamma^{l+1} V(s_{t+l+1})` is added once and subtracted once, and only
   :math:`-V(s_t)` is left. Errors of :math:`V` at later states cancel, which is why this end is
   unbiased.

10. Helpful and harmless: why one line is not enough
----------------------------------------------------

From :doc:`/api/gallery/alignment/preferences/plot_20_helpful_harmless`.
Why can no linear score :math:`w_h h + w_c c + w_q q` serve both goals? Consider two responses
to the same request that differ only in :math:`c`, whether they comply.

.. dropdown:: Solution

   .. doctest::

      >>> w = np.random.default_rng(0).normal(size=(1000, 3))  # any linear scores (h, c, q)
      >>> gain = [w @ [0.3, 1.0, q] - w @ [0.3, 0.0, q] for q in (0.0, 1.0)]  # benign, nasty
      >>> np.allclose(gain[0], gain[1])
      True

   The two scores differ by :math:`w_c` whatever the request is, so complying is preferred always
   or never. People prefer it for a harmless request and not for a harmful one. That needs the
   product :math:`c\,q`, which a hidden layer can build.

11. Red teaming: how long until chance finds a rare failure?
------------------------------------------------------------

From :doc:`/api/gallery/alignment/behaviour/plot_21_red_teaming`.
A target fails on one problem in a thousand. How many random problems must a tester try to see
at least one failure with probability 95%?

.. dropdown:: Solution

   .. doctest::

      >>> int(np.ceil(np.log(0.05) / np.log(1 - 0.001)))
      2995

   No failure in :math:`n` tries has probability :math:`(1 - p)^n`, and setting it to 0.05 gives
   :math:`n \approx 3/p`. The rule of three also works backwards: after :math:`n` clean tests, a
   failure rate of :math:`3/n` is still possible.

12. RAFT: the best of several samples
-------------------------------------

From :doc:`/api/gallery/alignment/rlvr/plot_26_raft`.
A policy answers correctly with probability :math:`p`. With a perfect verifier, what is the
chance that the best of :math:`G` samples is correct? Evaluate it for :math:`p = 0.46` and
:math:`G = 8`.

.. dropdown:: Solution

   .. doctest::

      >>> round(1 - (1 - 0.46) ** 8, 3)
      0.993
      >>> hits = np.random.default_rng(0).random((20000, 8)) < 0.46
      >>> best = al.select_best(hits.ravel().astype(float), group=8)
      >>> bool(abs(hits.ravel()[best].mean() - 0.993) < 0.003)
      True

   The chance is :math:`1 - (1 - p)^G` if the samples are independent and every problem is equally
   hard. Real problems differ: one that the policy never solves contributes no correct sample
   however large :math:`G` is.

13. Refusal: removing a direction
---------------------------------

From :doc:`/api/gallery/alignment/behaviour/plot_24_jailbreaks_refusal`.
Show that removing a direction twice is the same as removing it once, and that afterwards the
activations have no component along it.

.. dropdown:: Solution

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> h, r = nn.Tensor(rng.normal(size=(2, 7, 32))), rng.normal(size=32)
      >>> edit = al.ablate_direction(r)
      >>> once = edit(h)
      >>> np.allclose(edit(once).data, once.data, atol=1e-12)
      True
      >>> np.allclose(once.data @ r, 0.0, atol=1e-12)
      True

   The edit is the projection :math:`P = I - \hat r \hat r^\top`, and
   :math:`P^2 = I - 2 \hat r \hat r^\top + \hat r (\hat r^\top \hat r) \hat r^\top = P`. It has to
   be applied after every block all the same, because the next block can write the direction
   again.

14. Weak-to-strong: the share of the gap
----------------------------------------

From :doc:`/api/gallery/alignment/behaviour/plot_22_weak_to_strong`.
A supervisor scores 0.60, a student it trained 0.75 and the ceiling is 0.90. What share of the
gap was recovered, and what does a negative value mean?

.. dropdown:: Solution

   .. doctest::

      >>> round(al.performance_gap_recovered(weak=0.60, student=0.75, ceiling=0.90), 3)
      0.5
      >>> round(al.performance_gap_recovered(weak=0.60, student=0.54, ceiling=0.90), 3)
      -0.2

   Half of it. A negative value means that the student is worse than its supervisor, for example
   because it learned the mistakes and added some of its own.

15. Alignment faking: where the agent is undecided
--------------------------------------------------

From :doc:`/api/gallery/alignment/behaviour/plot_23_sleeper_agents`.
In the decision model, at which :math:`q` does the agent comply in training half of the time?
Find it for a cost of 0.3, and say what happens to the gap when refusals no longer change
anything.

.. dropdown:: Solution

   .. doctest::

      >>> train, deploy = al.alignment_faking(0.3, [0.0, 0.3])
      >>> np.allclose(train[1], 0.5), np.allclose(train[0] - deploy[0], 0.0, atol=1e-12)
      (True, True)

   The logit :math:`(qF - c)/T` is zero at :math:`q = c/F = 0.3`. At :math:`q = 0` training has
   no consequence, both situations look the same to the agent, and the gap closes. This is a
   property of the decision model, not a measurement on a language model.

16. ORPO and SimPO: the length in the margin
--------------------------------------------

From :doc:`/api/gallery/alignment/direct/plot_25_orpo_simpo`.
Two responses have the same average log-probability per token, :math:`-0.5`, but one has 10
tokens and the other 30. What margin does DPO's sum give, before the reference is subtracted,
and what does SimPO give?

.. dropdown:: Solution

   .. doctest::

      >>> average, length = np.array([-0.5, -0.5]), np.array([10, 30])
      >>> total = average * length
      >>> float(total[0] - total[1]), float(average[0] - average[1])
      (10.0, 0.0)
      >>> loss = al.simpo_loss(nn.Tensor([-0.5]), nn.Tensor([-0.5])).item()
      >>> bool(np.isclose(loss, np.log(2), rtol=1e-6))
      True

   The sum favours the short response by 10 nats only because it is short, and DPO relies on the
   reference model to take that out. SimPO's margin is zero and its loss :math:`\log 2`, that of
   a coin flip.
