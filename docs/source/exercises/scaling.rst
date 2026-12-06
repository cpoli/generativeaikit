Exercises: generativeaikit.scaling
==================================

.. include:: /_generated/nav/scaling.rst

Each problem comes from the exercise at the end of a gallery example. Try it in the
example's notebook first, then open the solution. Every solution is run by the
documentation build, so its code is known to work. The problems follow the order of
:doc:`the history page </history/scaling_breakthroughs>`. They use the bundled
checkpoints and each runs in about a second; the exercises that need training are left
to the notebooks.

.. testsetup:: *

   sc = generativeaikit.scaling
   sweep = sc.checkpoint_sweep()
   N, D, L = sweep.params, sweep.tokens, sweep.loss

1. Hestness: a power law without its floor
------------------------------------------

From :doc:`/api/gallery/scaling/laws/plot_03_hestness`. Fit the best losses of the
``data`` checkpoint without the irreducible term. Which exponent does the fit report,
and what does it predict for ten times the full split?

.. dropdown:: Solution

   .. doctest::

      >>> t = sc.checkpoint_table("data")
      >>> unique = np.unique(t["unique"])
      >>> best = np.array([np.min(t["loss"][t["unique"] == u]) for u in unique])
      >>> floor = sc.fit_power_law(unique, best)
      >>> pure = sc.fit_power_law(unique, best, irreducible=False)
      >>> round(floor.alpha, 2), round(pure.alpha, 2)
      (0.55, 0.05)
      >>> round(floor.rmse, 4), round(pure.rmse, 4)
      (0.0061, 0.0345)
      >>> x = 10 * unique[-1]
      >>> round(float(floor.predict(x)), 3), round(float(pure.predict(x)), 3)
      (2.105, 1.832)

   Without a floor, the fit has to bend the curve with a tiny exponent. It misses the
   points by more than five times as much and predicts that ten times the data would
   cut the loss by a quarter of a nat. The floored fit says the model is already within
   0.01 nats of its limit. Extrapolations from small slices depend mostly on whether the
   floor is in the model.

2. Kaplan versus Chinchilla: the floor again
--------------------------------------------

From :doc:`/api/gallery/scaling/laws/plot_05_kaplan`. Fit Chinchilla's form to the same
33 runs and compare the two fits' rmse in :math:`\log L`.

.. dropdown:: Solution

   .. doctest::

      >>> kaplan = sc.fit_kaplan(N, D, L)
      >>> chin = sc.fit_chinchilla(N, D, L)
      >>> chin_rmse = float(np.sqrt(np.mean((np.log(chin.predict(N, D)) - np.log(L)) ** 2)))
      >>> round(kaplan.rmse, 4), round(chin_rmse, 4)
      (0.0381, 0.0249)
      >>> round(chin.E, 2)
      1.24

   Both forms have five parameters, but Chinchilla's separate terms and irreducible
   :math:`E` cut the error by a third. Kaplan's product form has no floor, so it cannot
   flatten towards the irreducible loss.

3. Chinchilla: how much does one budget move the exponent?
----------------------------------------------------------

From :doc:`/api/gallery/scaling/compute/plot_09_chinchilla`. Drop the smallest budget,
refit approach 3 and compare :math:`a`.

.. dropdown:: Solution

   .. doctest::

      >>> keep = sweep.budget > sweep.budget.min()
      >>> full = sc.fit_chinchilla(N, D, L)
      >>> part = sc.fit_chinchilla(N[keep], D[keep], L[keep])
      >>> int(keep.sum()), round(full.a, 3), round(part.a, 3)
      (25, 0.44, 0.425)

   One budget in four moves :math:`a` by 0.015. That is much less than the bootstrap
   interval's width of about 0.2 in the example, and far less than the gap to approach
   2's 0.82. The surface fit is stable; the two approaches disagree because the
   parabola vertices of four budgets are a noisier estimate than one surface through all
   33 runs.

4. Muennighoff: the limit of repetition
---------------------------------------

From :doc:`/api/gallery/scaling/compute/plot_13_muennighoff`. With the fitted
:math:`R^*`, how many epochs over 16k unique tokens give 90% of the largest possible
:math:`D'`? What :math:`D'` does infinite repetition reach?

.. dropdown:: Solution

   .. doctest::

      >>> t = sc.checkpoint_table("data")
      >>> U, tokens, loss = t["unique"], t["tokens"], t["loss"]
      >>> full = U == U.max()
      >>> fresh = sc.fit_power_law(tokens[full], loss[full], irreducible=False)
      >>> rep_runs = (U >= 16_000) & ~full & (tokens > U)
      >>> rep = sc.fit_repetition(U[rep_runs], tokens[rep_runs], loss[rep_runs], fresh)
      >>> limit = 16_000 * (1 + rep.R_star)
      >>> repeats = -rep.R_star * np.log(1 - (0.9 * limit - 16_000) / (16_000 * rep.R_star))
      >>> round(rep.R_star, 1), round(limit), round(float(1 + repeats), 1)
      (19.5, 328504, 45.0)
      >>> D_prime = rep.effective_tokens(16_000.0, 16_000.0 * (1 + repeats))
      >>> bool(abs(float(D_prime) / limit - 0.9) < 1e-10)
      True

   Solve :math:`U + U R^*(1 - e^{-R/R^*}) = 0.9\,U(1 + R^*)` for :math:`R`. About 45
   epochs reach 90% of the limit, and no amount of repetition gets past
   :math:`U(1 + R^*)`, about 20 times the unique data.

5. Sardana and Frankle: when inference costs as much as training
----------------------------------------------------------------

From :doc:`/api/gallery/scaling/compute/plot_14_sardana_frankle`. For which demand
:math:`D_{\mathrm{inf}}` does inference first cost as much as training in the
inference-aware plan for a loss of 2.3?

.. dropdown:: Solution

   .. doctest::

      >>> fit = sc.fit_chinchilla(N, D, L)
      >>> def ratio(demand):
      ...     plan = sc.inference_optimal(fit, 2.3, demand)
      ...     return plan.inference_flops / plan.train_flops
      >>> lo, hi = 1e6, 1e8
      >>> for _ in range(40):
      ...     mid = float(np.sqrt(lo * hi))
      ...     lo, hi = (mid, hi) if ratio(mid) < 1 else (lo, mid)
      >>> f"{lo:.2g}", round(ratio(lo), 3)
      ('1.6e+07', 1.0)

   The ratio rises with demand, so bisection in :math:`\log D_{\mathrm{inf}}` finds the
   crossing. At about :math:`1.6 \times 10^7` inference tokens, between the example's
   demands of :math:`10^7` and :math:`10^8`, serving and training cost the same.

6. Porian: counting half the head
---------------------------------

From :doc:`/api/gallery/scaling/compute/plot_15_porian`. Refit approach 3 counting only
half the output projection. Does :math:`a` land between the two fits?

.. dropdown:: Solution

   .. doctest::

      >>> a = [sc.fit_chinchilla(N + f * sweep.head_params, D, L).a for f in (0.0, 0.5, 1.0)]
      >>> [round(v, 3) for v in a]
      [0.44, 0.411, 0.391]

   Yes. The exponent falls steadily as more of the head is counted. The head is a large
   share of the small models and a small share of the large ones, so counting it makes
   the large models relatively cheaper and flattens the growth of :math:`N_{\mathrm{opt}}`.

7. Snell: weighted majority voting
----------------------------------

From :doc:`/api/gallery/scaling/phenomena/plot_16_snell`. Weighted majority voting sums
each answer's probability instead of counting it. Implement it for :math:`k = 16` and
compare it with plain voting and best-of-16 for each model size.

.. dropdown:: Solution

   .. doctest::

      >>> t = sc.checkpoint_table("emergence")
      >>> def weighted(answers, correct, logp):
      ...     hits = []
      ...     for row, ok, lp in zip(answers, correct, logp, strict=True):
      ...         totals = {}
      ...         for a, w in zip(row.tolist(), np.exp(lp), strict=True):
      ...             totals[a] = totals.get(a, 0.0) + w
      ...         top = max(totals, key=totals.get)
      ...         hits.append(bool(ok[row.tolist().index(top)]))
      ...     return float(np.mean(hits))
      >>> for n, a, ok, lp in zip(t["params"], t["answers"], t["solved"], t["logp"], strict=True):
      ...     w = weighted(a, ok, lp)
      ...     v = sc.majority_vote_accuracy(a, ok, 16)
      ...     b = sc.best_of_n_accuracy(ok, lp, 16)
      ...     print(f"{n:6.0f} {w:.3f} {v:.3f} {b:.3f}")
         496 0.010 0.013 0.013
        1760 0.103 0.067 0.123
        3792 0.237 0.197 0.270
        6592 0.307 0.253 0.343
       14496 0.923 0.910 0.917
       25472 0.970 0.963 0.963

   The columns are weighted voting, plain voting and best-of-16. Weighting beats plain
   voting for every model except the smallest, where almost nothing is right and the
   probabilities carry no signal. On the small and middle models best-of-16 still wins,
   because one confident correct sample outweighs many weak wrong ones. On the two
   largest models the weighted vote is best: summing the probabilities pools the
   evidence that best-of-N throws away.
