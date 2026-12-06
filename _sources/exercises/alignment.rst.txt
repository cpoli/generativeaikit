Exercises: generativeaikit.alignment
====================================

.. include:: /_generated/nav/alignment.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build, so its code is known to work. The problems
follow the order of :doc:`the history page </history/alignment_breakthroughs>`.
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
