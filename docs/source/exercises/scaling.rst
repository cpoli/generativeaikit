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

2. McCandlish: the critical batch without noise
-----------------------------------------------

From :doc:`/api/gallery/scaling/compute/plot_22_gradient_noise_scale`. Without label
noise the noise scale is 51 throughout. Check that the critical batch size follows, and find
what training at the critical batch costs in steps and in examples.

.. dropdown:: Solution

   .. doctest::

      >>> batch = 2 ** np.arange(1, 13)
      >>> fit = sc.fit_critical_batch(batch, sc.sgd_steps_to_target(batch, noise=0.0))
      >>> bool(np.isclose(fit.critical_batch, 51, rtol=0.1))
      True
      >>> B = fit.critical_batch
      >>> round(float(fit.steps(B) / fit.min_steps), 6), round(float(fit.examples(B) / fit.min_examples), 6)
      (2.0, 2.0)

   The fit gives 53. The critical batch costs twice the fewest possible steps and twice the
   fewest possible examples, which makes it a fair compromise between time and compute.

3. Rosenfeld: parameters or tokens?
-----------------------------------

From :doc:`/api/gallery/scaling/laws/plot_19_constructive_prediction`. Fit all 33 runs.
For a model with 10,000 parameters trained on a million tokens, which lowers the predicted loss
more: twice the parameters or twice the tokens?

.. dropdown:: Solution

   .. doctest::

      >>> fit = sc.fit_constructive(N, D, L, e0=np.log(84))
      >>> now, larger, longer = fit.predict([1e4, 2e4, 1e4], [1e6, 1e6, 2e6])
      >>> print(f"{now:.2f} {larger:.2f} {longer:.2f}")
      2.28 2.17 2.17

   They are worth the same, about 0.11 nats each. Both double the compute, so this model sits
   close to the compute-optimal allocation, where neither resource is the better buy.

4. Nakkiran: no noise, no second descent
----------------------------------------

From :doc:`/api/gallery/scaling/theory/plot_18_deep_double_descent`. Remove the label
noise with ``noise=0.0`` in :func:`~generativeaikit.scaling.epoch_wise_curve`. Does training longer
still hurt at any point?

.. dropdown:: Solution

   .. doctest::

      >>> times = np.geomspace(0.1, 1e5, 49)
      >>> clean = sc.epoch_wise_curve(times, noise=0.0).test_error
      >>> noisy = sc.epoch_wise_curve(times).test_error
      >>> bool(np.all(np.diff(clean) <= 1e-12)), bool(np.all(np.diff(noisy) <= 1e-12))
      (True, False)

   No. Without noise the error only falls, here to zero, because there are more points than
   features. The fast features rise only because they fit noise, which is why label noise made
   the effect so clear in the paper's experiments.

5. Kaplan versus Chinchilla: the floor again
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

6. Bahri: a slower spectrum
---------------------------

From :doc:`/api/gallery/scaling/theory/plot_17_explaining_scaling_laws`. Repeat the
resolution-limited sweep with ``alpha=0.5``. Which exponent do you expect, and is it the same in
data and in width?

.. dropdown:: Solution

   .. doctest::

      >>> def slope(x, y):
      ...     return np.polyfit(np.log(x), np.log(y), 1)[0]
      >>> sizes = [8, 16, 32, 64, 128]
      >>> data = [sc.spectral_regression_loss(n, 1000, alpha=0.5, trials=6) for n in sizes]
      >>> width = [sc.spectral_regression_loss(1000, p, alpha=0.5, trials=6) for p in sizes]
      >>> print(f"{slope(sizes, data):.2f} {slope(sizes, width):.2f}")
      -0.54 -0.53

   Theory gives :math:`-\alpha = -0.5` for both. The measured slopes are slightly steeper, because
   the spectrum is cut off at 1000 directions and a student close to the cut has less left to
   learn.

7. Clark: when routing stops helping
------------------------------------

From :doc:`/api/gallery/scaling/laws/plot_23_routed_models`. For language models with
sparse routing, Clark et al. report :math:`a = -0.082`, :math:`b = -0.108`, :math:`c = 0.009`,
:math:`d = 1.104`, :math:`E_\mathrm{start} = 1.847` and :math:`E_\max = 314.5`. At what size does
routing stop helping, and what are 64 experts worth at a billion parameters?

.. dropdown:: Solution

   .. doctest::

      >>> fit = sc.RoutedFit(
      ...     a=-0.082, b=-0.108, c=0.009, d=1.104, E_start=1.847, E_max=314.5, rmse=0.0
      ... )
      >>> print(f"{fit.cutoff:.1e} {float(fit.effective_parameters(1e9, 64)):.1e}")
      1.0e+12 3.1e+09

   Routing stops helping at about a trillion parameters per token. At a billion, 64 experts do the
   work of a dense model three times the size, at the compute of the small one. The law was fitted
   with a fixed number of training tokens, so longer training can move both numbers.

8. Chinchilla: how much does one budget move the exponent?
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

9. Sorscher: easy or hard examples
----------------------------------

From :doc:`/api/gallery/scaling/theory/plot_20_data_pruning`. With very little data the
hard examples hurt. Compare ``keep="hard"`` and ``keep="easy"`` at 1 and at 8 examples per
dimension, keeping a quarter.

.. dropdown:: Solution

   .. doctest::

      >>> random = sc.pruned_perceptron_error([1, 8], 1.0)
      >>> hard = sc.pruned_perceptron_error([1, 8], 0.25, keep="hard")
      >>> easy = sc.pruned_perceptron_error([1, 8], 0.25, keep="easy")
      >>> for name, e in (("random", random), ("hard", hard), ("easy", easy)):
      ...     print(f"{name:6s} {e[0]:.2f} {e[1]:.3f}")
      random 0.25 0.059
      hard   0.40 0.013
      easy   0.13 0.030

   With one example per dimension the easy examples halve the error and the hard ones raise it: the
   student must first find the rough direction of the boundary. With eight, the hard ones win,
   because only examples near the boundary can still move it.

10. Caballero: how many breaks?
-------------------------------

From :doc:`/api/gallery/scaling/laws/plot_25_broken_scaling_laws`. Extra breaks always fit
better. Fit 0 to 2 breaks to the odd points of a smooth crossover,
:math:`y = 1 / (1 + (x/100)^2)` with 2% noise, and compare the errors on the even points.

.. dropdown:: Solution

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> x = np.geomspace(1, 1e4, 40)
      >>> y = np.exp(0.02 * rng.normal(size=40)) / (1 + (x / 100) ** 2)
      >>> for k in range(3):
      ...     fit = sc.fit_broken_power_law(x[::2], y[::2], breaks=k, starts=20)
      ...     held_out = np.sqrt(np.mean(np.log(fit.predict(x[1::2]) / y[1::2]) ** 2))
      ...     print(f"{k} breaks: {held_out:.2f}")
      0 breaks: 1.26
      1 breaks: 0.01
      2 breaks: 0.01

   One break is enough: it brings the held-out error down to the noise, and a second gains nothing
   that matters. Held-out points between the fitted ones are an easy test, though. They cannot
   warn of a break beyond the largest :math:`x`.

11. Michaud: from parameters to data
------------------------------------

From :doc:`/api/gallery/scaling/phenomena/plot_21_quantization_model`. Kaplan et al. measured
an exponent near 0.08 in parameters for language models. Which exponent in data does the
quantization model give for :math:`\alpha = 0.5`, and for 0.08?

.. dropdown:: Solution

   .. doctest::

      >>> def slope(x, y):
      ...     return np.polyfit(np.log(x), np.log(y), 1)[0]
      >>> samples = np.geomspace(1e3, 1e5, 9)
      >>> run = sc.learn_quanta(samples, alpha=0.5, n_quanta=100_000)
      >>> print(f"measured {-slope(samples, run.loss):.2f}, theory {0.5 / 1.5:.2f}")
      measured 0.34, theory 0.33
      >>> print(f"{0.08 / 1.08:.3f}")
      0.074

   The exponent in data is :math:`\alpha / (1 + \alpha)`, always below the one in parameters. For a
   small :math:`\alpha` the two are almost equal.

12. Muennighoff: the limit of repetition
----------------------------------------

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

13. Sardana and Frankle: when inference costs as much as training
-----------------------------------------------------------------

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

14. Porian: counting half the head
----------------------------------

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

15. Snell: weighted majority voting
-----------------------------------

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

16. Kumar: one more bit
-----------------------

From :doc:`/api/gallery/scaling/laws/plot_24_scaling_laws_for_precision`. Find the best run length for each
size at 4 bits. Does one more bit allow longer training?

.. dropdown:: Solution

   .. doctest::

      >>> t = sc.checkpoint_table("precision")
      >>> for size in np.unique(t["params"]):
      ...     rows = t["params"] == size
      ...     rounded = t["loss"][rows, None] + t["degradation"][rows]
      ...     best = t["tokens"][rows][np.argmin(rounded, axis=0)]
      ...     print(f"{size:6.0f} {best[0]:8.0f} {best[1]:8.0f}")
        1760   512000  1024000
        6592   256000  2048000
       25472   512000  1024000

   The columns are the best numbers of training tokens at 3 and at 4 bits. The extra bit allows two
   to eight times longer training, and even at 4 bits the longest run, 4 million tokens, is never
   the best one.
