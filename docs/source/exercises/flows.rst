Normalizing flows: exercises
============================

.. include:: /_generated/nav/flows.rst

One exercise per gallery example of :mod:`generativeaikit.flows`. Problems 1 to 18 and 19 to
25 each follow the order of the :doc:`history </history/flows_breakthroughs>`. Each starts from
the example's own setup, usually standardized moons, keeps training budgets to a few hundred steps so the solutions run in
seconds, and checks its answer numerically. ``x`` holds 1000 standardized moons points and
``xm`` 2000.

.. testsetup:: *

   import numpy as np

   from generativeaikit import datasets
   from generativeaikit import flows as fl
   from generativeaikit import neural as nn

   x = datasets.moons(1000, seed=0).x
   x = (x - x.mean(0)) / x.std(0)
   xm = datasets.moons(2000, seed=0).x
   xm = (xm - xm.mean(0)) / xm.std(0)

1. Gaussianization: more iterations
-----------------------------------

From :doc:`/api/gallery/flows/foundations/plot_01_gaussianization`. Fit 12 iterations instead of 6 on 500 moons points and score the first 6 and all 12 layers on a held-out sample. Does the extra depth help?

.. dropdown:: Solution

   .. doctest::

      >>> r = fl.fit_gaussianization(x[:500], iterations=12, rotation="random", centers=500)
      >>> held = datasets.moons(1000, seed=1).x
      >>> held = (held - held.mean(0)) / held.std(0)
      >>> six = fl.FlowSequence(r.flow.layers[:6])
      >>> print(round(float(r.nll[5]), 2), round(float(r.nll[11]), 2))
      2.12 1.98
      >>> print(round(float(-fl.log_prob(six, held).data.mean()), 2), round(float(-fl.log_prob(r.flow, held).data.mean()), 2))
      2.86 12.79

   The training NLL keeps falling, but the held-out NLL of the 12-layer flow is far worse:
   every layer is a kernel density estimate centred on the training points, and stacking
   more of them carves the density into the sample until held-out points land in its
   tails. Iterative Gaussianization has no gradient and no regularizer, so the number of
   layers is its only capacity control and must be chosen on held-out data.

2. NICE: without the scaling layer
----------------------------------

From :doc:`/api/gallery/flows/foundations/plot_02_nice`. Train the four additive couplings with and without the final ``Scaling`` on moons stretched by a factor of 3, and compare the NLL with the fitted Gaussian's :math:`\log 2\pi + 1 + 2 \log 3`.

.. dropdown:: Solution

   .. doctest::

      >>> nll = {}
      >>> for keep in (True, False):
      ...     layers = fl.coupling_stack(2, 4, "additive", hidden=[32, 32], seed=0)
      ...     flow = fl.FlowSequence(layers if keep else layers[:-1])
      ...     _ = fl.fit_flow(flow, 3 * x, steps=300, batch=128, lr=5e-3, seed=0)
      ...     nll[keep] = round(float(-fl.log_prob(flow, 3 * x).data.mean()), 2)
      ...
      >>> nll, round(float(np.log(2 * np.pi) + 1 + 2 * np.log(3)), 2)
      ({True: 4.38, False: 6.52}, 5.04)

   Without the scaling the flow is volume-preserving: it can move mass but not shrink the
   area it occupies, so :math:`\log p(x) = \log \phi(f(x))` with :math:`f(x)` as spread
   out as the data, nine times the area of the base's typical set. The NLL stays above
   even a fitted Gaussian; one diagonal scaling fixes it.

3. MADE: a finer grid
---------------------

From :doc:`/api/gallery/flows/autoregressive/plot_03_made`. Use ``bits=4`` (256 cells). How far above the empirical entropy does the NLL settle, and what does a held-out sample say?

.. dropdown:: Solution

   .. doctest::

      >>> held = datasets.moons(1000, seed=1).x
      >>> held = (held - held.mean(0)) / held.std(0)
      >>> codes = fl.binary_codes(x, bits=4, lim=2.5)
      >>> made = fl.MADE(8, hidden=[64], rng=0)
      >>> opt = nn.Adam(made.parameters(), lr=1e-2)
      >>> gen = np.random.default_rng(0)
      >>> for _ in range(600):
      ...     loss = made.log_prob_binary(codes[gen.integers(0, len(codes), 256)]).mean() * -1.0
      ...     opt.zero_grad()
      ...     loss.backward()
      ...     opt.step()
      ...
      >>> cell = codes @ (1 << np.arange(7, -1, -1))
      >>> p = np.bincount(cell, minlength=256) / len(cell)
      >>> entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum())
      >>> train = float(-made.log_prob_binary(codes).data.mean())
      >>> test = float(-made.log_prob_binary(fl.binary_codes(held, bits=4, lim=2.5)).data.mean())
      >>> print(round(entropy, 2), round(train, 2), round(test, 2))
      4.29 4.39 4.48

   The empirical entropy is a lower bound on the training NLL, and with 256 cells and 1000
   points it is itself optimistic: many cells hold one or two points. The model sits about
   0.1 nats above it and generalizes with a similar gap, because the masks force it to
   share structure across cells instead of memorizing their counts.

4. Planar flows: how many layers
--------------------------------

From :doc:`/api/gallery/flows/variational/plot_04_planar_flows`. Train :math:`K = 4, 8, 32` planar layers for 500 steps each on the ring energy and report :math:`\mathrm{KL}(q \| p)`.

.. dropdown:: Solution

   .. doctest::

      >>> log_z = fl.grid_log_partition(lambda a: fl.ring_energy(a).data, lim=4.0)
      >>> z = np.random.default_rng(1).normal(size=(4000, 2))
      >>> for k in (4, 8, 32):
      ...     flow = fl.FlowSequence([fl.PlanarFlow(2, rng=i) for i in range(k)])
      ...     _ = fl.fit_reverse_kl(flow, fl.ring_energy, steps=500, batch=128, lr=1e-2)
      ...     with nn.no_grad():
      ...         xs, ld = flow.inverse_and_log_det(nn.Tensor(z))
      ...         log_q = fl.standard_normal_log_prob(nn.Tensor(z)).data - ld.data
      ...     print(k, round(float((log_q + fl.ring_energy(xs).data).mean() + log_z), 2))
      ...
      4 0.8
      8 0.8
      32 1.3

   At a fixed budget more layers do not help: 4 and 8 layers reach the same KL and 32 is
   worse, because each planar layer is a single bend and a deep stack of them is a long,
   poorly conditioned chain to optimize. Rezende and Mohamed trained far longer. One affine
   coupling, whose scale and shift are whole networks, does the work of many planar layers,
   which is why coupling layers replaced them.

5. RealNVP: where the flow stretches
------------------------------------

From :doc:`/api/gallery/flows/foundations/plot_05_realnvp`. Map a grid of base points through ``flow.inverse`` and use the inverse's log-determinant to say where the flow stretches and where it compresses space.

.. dropdown:: Solution

   .. doctest::

      >>> flow = fl.FlowSequence(fl.coupling_stack(2, 6, "affine", hidden=[32, 32], seed=0))
      >>> _ = fl.fit_flow(flow, x, steps=300, batch=128, lr=5e-3, seed=0)
      >>> u = np.linspace(-2, 2, 21)
      >>> grid = np.stack(np.meshgrid(u, u), -1).reshape(-1, 2)
      >>> with nn.no_grad():
      ...     xs, ld = flow.inverse_and_log_det(nn.Tensor(grid))
      ...
      >>> log_phi = fl.standard_normal_log_prob(nn.Tensor(grid)).data
      >>> bool(np.allclose(fl.log_prob(flow, xs.data).data, log_phi - ld.data))
      True

   The check is the change of variables read backwards, :math:`\log p(x) = \log
   \phi(z) - \log|\det \partial x / \partial z|`. Where the inverse compresses space
   (negative log-determinant) the data density is higher than the base density at the
   same point: the grid lines bunch together on the two moons. Where it stretches, in the
   gap between the moons and around their tips, the lines spread out and the density
   falls below the base's.

6. IAF against MAF
------------------

From :doc:`/api/gallery/flows/autoregressive/plot_06_iaf`. Replace the IAF layers by MAF layers and train both by reverse KL for 100 steps. Compare the KL and the time.

.. dropdown:: Solution

   .. doctest::

      >>> fits = {}
      >>> for cls in (fl.IAF, fl.MAF):
      ...     flow = fl.FlowSequence([cls(2, hidden=[32, 32], rng=0), fl.Permute([1, 0]), cls(2, hidden=[32, 32], rng=1)])
      ...     fits[cls.__name__] = fl.fit_reverse_kl(flow, fl.ring_energy, steps=100, batch=128, lr=5e-3, seed=0)
      ...
      >>> [round(float(f.losses[-1]), 2) for f in fits.values()]
      [0.91, 0.9]
      >>> fits["MAF"].seconds > fits["IAF"].seconds
      True

   Both families are equally expressive here, so the losses agree. Reverse KL needs
   *samples* and their densities: IAF draws them in one network pass, while MAF's inverse
   runs its MADE once per dimension and differentiates through every pass. In 2D that is
   twice the work; in :math:`d` dimensions it is :math:`d` times, which is why IAF is the
   variational flow and MAF the density estimator.

7. MAF without permutations
---------------------------

From :doc:`/api/gallery/flows/autoregressive/plot_07_maf`. Drop the ``Permute`` layers. Which conditional must the model express, and does the NLL suffer?

.. dropdown:: Solution

   .. doctest::

      >>> nll = {}
      >>> for perm in (True, False):
      ...     layers = []
      ...     for i in range(3):
      ...         layers.append(fl.MAF(2, hidden=[32, 32], rng=i))
      ...         if perm and i < 2:
      ...             layers.append(fl.Permute([1, 0]))
      ...     flow = fl.FlowSequence(layers)
      ...     _ = fl.fit_flow(flow, x, steps=500, batch=128, lr=5e-3, seed=0)
      ...     nll[perm] = round(float(-fl.log_prob(flow, x).data.mean()), 2)
      ...
      >>> nll
      {True: 2.06, False: 2.37}

   Without permutations every layer uses the same order, so the first coordinate is only
   ever transformed by constants: its marginal :math:`p(x_1)` stays Gaussian through all
   three layers and only :math:`p(x_2 \mid x_1)` is learned. The moons' :math:`x_1`
   marginal is far from Gaussian, and the NLL is about 0.3 nats worse.

8. Glow: sampling temperature
-----------------------------

From :doc:`/api/gallery/flows/foundations/plot_08_glow`. Sample with :math:`z \sim \mathcal N(0, T^2 I)` for :math:`T = 0.5, 0.7, 1`. What happens to the moons as :math:`T` falls?

.. dropdown:: Solution

   .. doctest::

      >>> flow = fl.FlowSequence(fl.glow_stack(2, 4, "lu", hidden=[32, 32], seed=0))
      >>> _ = fl.fit_flow(flow, x, steps=400, batch=128, lr=5e-3, seed=0)
      >>> z = np.random.default_rng(1).normal(size=(2000, 2))
      >>> for t in (0.5, 0.7, 1.0):
      ...     s = flow.inverse(t * z).data
      ...     print(t, round(float(s.std()), 2))
      ...
      0.5 0.79
      0.7 0.84
      1.0 0.9

   Lower temperature pulls the samples towards the image of the base's mode: the spread
   falls and the samples crowd onto the high-density middles of the moons while the tips
   empty. Kingma and Dhariwal used :math:`T \approx 0.7` to trade diversity for cleaner
   faces; on a 2D toy the trade is visible as lost coverage, not sharper samples.

9. Neural ODE: two RK4 steps or sixteen
---------------------------------------

From :doc:`/api/gallery/flows/continuous/plot_09_neural_ode`. Train with ``steps=2`` and ``steps=16`` (100 Adam steps, a smaller field). How do the time, the NLL and the log-determinant error change?

.. dropdown:: Solution

   .. doctest::

      >>> for steps in (2, 16):
      ...     cnf = fl.CNF(2, hidden=[16, 16], steps=steps, rng=0)
      ...     fit = fl.fit_flow(cnf, x, steps=100, batch=128, lr=1e-2, seed=0)
      ...     ld = cnf.log_det(x[:50]).data
      ...     err = float(np.max(np.abs(ld - fl.brute_force_log_det(lambda a: cnf.forward(a).data, x[:50]))))
      ...     print(steps, round(float(-fl.log_prob(cnf, x).data.mean()), 2), err < 1e-3)
      ...
      2 2.31 False
      16 2.31 True

   The NLL is the same, but with two steps it is the NLL of a different model: the
   discretized map, whose log-determinant no longer matches its own Jacobian
   (error about :math:`10^{-2}`, against :math:`4 \times 10^{-6}` at 16 steps). Because
   generativeaikit backpropagates through the fixed steps, the coarse model is trained consistently
   and costs eight times less, but it is not the continuous flow, and its density need not
   integrate to one.

10. FFJORD: several probes
--------------------------

From :doc:`/api/gallery/flows/continuous/plot_10_ffjord`. Average :math:`k` Rademacher probes. How does the standard deviation scale, and when does the estimator cost as much as the exact trace?

.. dropdown:: Solution

   .. doctest::

      >>> J = np.array([[1.0, 2.0], [-0.5, 3.0]])
      >>> for k in (1, 4, 16):
      ...     e = fl.rademacher((4000, k, 2), seed=0)
      ...     est = np.einsum("nki,ij,nkj->nk", e, J, e).mean(1)
      ...     print(k, round(float(est.mean()), 1), round(float(est.std()), 2), round(abs(J[0, 1] + J[1, 0]) / np.sqrt(k), 2))
      ...
      1 4.0 1.5 1.5
      4 4.0 0.75 0.75
      16 4.0 0.37 0.38

   For a Rademacher probe :math:`\varepsilon^\top J \varepsilon = \operatorname{tr} J +
   \sum_{i \ne j} \varepsilon_i \varepsilon_j J_{ij}`, so in 2D its variance is exactly
   :math:`(J_{12} + J_{21})^2` and the average of :math:`k` independent probes has standard
   deviation :math:`|J_{12} + J_{21}| / \sqrt k`. Each probe is one vector-Jacobian
   product and the exact trace takes :math:`d`, so :math:`k = d` probes cost as much as
   the exact answer: the estimator only pays in high dimensions.

11. Invertible ResNets: the tail bound
--------------------------------------

From :doc:`/api/gallery/flows/continuous/plot_11_iresnet`. Derive the truncation bound from :math:`|\operatorname{tr} J^k| \le d\,c^k` and check it for :math:`c = 0.9`.

.. dropdown:: Solution

   .. doctest::

      >>> c = 0.9
      >>> A = np.random.default_rng(0).normal(size=(2, 2))
      >>> A = c * A / np.linalg.norm(A, 2)
      >>> exact = np.log(abs(np.linalg.det(np.eye(2) + A)))
      >>> for n in (5, 10, 20):
      ...     err = abs(fl.power_series_log_det(nn.Tensor(A[None]), n).item() - exact)
      ...     bound = -2 * (np.log(1 - c) + sum(c**k / k for k in range(1, n + 1)))
      ...     print(n, bool(err <= bound), f"{bound:.1e}")
      ...
      5 True 9.4e-01
      10 True 3.7e-01
      20 True 7.8e-02

   The truncation error is :math:`|\sum_{k > n} (-1)^{k+1} \operatorname{tr}(J^k)/k| \le
   \sum_{k > n} d\,c^k / k`, and :math:`\sum_{k \ge 1} c^k / k = -\log(1 - c)`, so the
   error is at most :math:`-d\,[\log(1 - c) + \sum_{k=1}^n c^k / k]`. The measured
   errors sit far below it because the bound uses the spectral norm for every power, while
   the eigenvalues of a random matrix are smaller.

12. Neural spline flows: the number of bins
-------------------------------------------

From :doc:`/api/gallery/flows/autoregressive/plot_12_neural_spline_flows`. What does a spline with a single bin reduce to?

.. dropdown:: Solution

   .. doctest::

      >>> u = nn.Tensor(np.linspace(-2.5, 2.5, 7)[None, :])
      >>> params = nn.Tensor(np.random.default_rng(0).normal(size=(1, 7, 2)))
      >>> y, logd = fl.rq_spline(u, params, bound=3.0)
      >>> bool(np.allclose(y.data, u.data)), bool(np.allclose(logd.data, 0.0))
      (True, True)

   One bin spans the whole interval, so its width and height are both :math:`2B` and its
   slope is one; with boundary derivatives fixed to one to match the identity tails, the
   rational quadratic collapses to :math:`y = x`, whatever the parameters. More bins add
   knots; the example's eight-cell checkerboard needs at least as many bins as there are
   density jumps per coordinate to get near :math:`\log 8`.

13. Boltzmann generators: pure maximum likelihood
-------------------------------------------------

From :doc:`/api/gallery/flows/variational/plot_13_boltzmann_generators`. Set ``w_kl=0``. What fraction of samples reaches the right well?

.. dropdown:: Solution

   .. doctest::

      >>> data = fl.well_samples(1000, "left", seed=0)
      >>> flow = fl.FlowSequence([fl.RQSplineCoupling(2, hidden=[32, 32], bins=8, bound=4.0, parity=i % 2, rng=i) for i in range(4)])
      >>> _ = fl.fit_boltzmann(flow, fl.double_well_energy, data, steps=300, batch=128, w_ml=1.0, w_kl=0.0, lr=5e-3)
      >>> result = fl.reweight(flow, fl.double_well_energy, n=4000)
      >>> result.right_fraction < 0.02
      True

   Maximum likelihood on left-well data teaches the flow the left well only, so almost no
   samples reach the right one and the importance weights there rest on a handful of
   points: the free-energy estimate is noise. The reverse KL term is what makes a
   Boltzmann generator explore, because it rewards mass wherever :math:`e^{-u}` is large,
   seen or not.

14. Flow matching: the conditional path
---------------------------------------

From :doc:`/api/gallery/flows/matching/plot_14_flow_matching`. Show that :math:`x_1 - (1 - \sigma_{\min}) x_0` is the time derivative of :math:`x_t`, and that :math:`x_t` at :math:`t = 1` is :math:`\mathcal N(x_1, \sigma_{\min}^2 I)`.

.. dropdown:: Solution

   .. doctest::

      >>> gen = np.random.default_rng(0)
      >>> x0, x1, s = gen.normal(size=(20000, 2)), np.tile([[1.0, -2.0]], (20000, 1)), 0.05
      >>> xt, u = fl.matching_targets(x0, x1, np.ones(20000), "fm", s)
      >>> print(np.round(xt.mean(0), 2), np.round(xt.std(0), 3))
      [ 1. -2.] [0.05 0.05]
      >>> t, h = np.full(5, 0.3), 1e-6
      >>> plus, _ = fl.matching_targets(x0[:5], x1[:5], t + h, "fm", s)
      >>> minus, _ = fl.matching_targets(x0[:5], x1[:5], t - h, "fm", s)
      >>> _, u = fl.matching_targets(x0[:5], x1[:5], t, "fm", s)
      >>> bool(np.allclose(u, (plus - minus) / (2 * h))), bool(np.allclose(u, x1[:5] - (1 - s) * x0[:5]))
      (True, True)

   :math:`x_t = (1 - (1 - \sigma) t) x_0 + t x_1` is linear in :math:`t`, so its derivative
   is :math:`x_1 - (1 - \sigma) x_0`, constant along the path. At :math:`t = 1`,
   :math:`x_t = \sigma x_0 + x_1` with :math:`x_0 \sim \mathcal N(0, I)`: a Gaussian of
   width :math:`\sigma` around the data point. The learned marginal at :math:`t = 1` is
   therefore the data smoothed by :math:`\sigma_{\min}`, never the empirical points
   themselves.

15. Rectified flow: a third round
---------------------------------

From :doc:`/api/gallery/flows/matching/plot_15_rectified_flow`. Run a third round of reflow (600 steps per round). Does the straightness keep falling, and does the one-step sample improve?

.. dropdown:: Solution

   .. doctest::

      >>> z = np.random.default_rng(2).normal(size=(1000, 2))
      >>> v = fl.TanhMLP([2, 64, 64, 2], time=True, rng=0)
      >>> _ = fl.fit_matching(v, xm, "rectified", steps=600, batch=256, lr=5e-3, seed=0)
      >>> for k in (1, 2, 3):
      ...     r = fl.steps_report(v, seed=1)
      ...     print(k, round(float(r.straightness), 3), round(fl.sliced_wasserstein(fl.integrate(v, z, 1), xm[:1000]), 2))
      ...     if k < 3:
      ...         pairs = fl.reflow_pairs(v, 2000, steps=32, seed=3 + k)
      ...         v = fl.TanhMLP([2, 64, 64, 2], time=True, rng=0)
      ...         _ = fl.fit_matching(v, xm, "rectified", steps=600, batch=256, lr=5e-3, pairs=pairs, seed=0)
      ...
      1 0.809 0.78
      2 0.004 0.11
      3 0.003 0.12

   The first reflow does nearly all the work; the second barely changes the straightness,
   and the one-step sample gets no better (slightly worse). Each round fits the previous
   field's endpoints, so its errors compound, which is why Liu et al. stopped at two
   rounds and distilled.

16. Stochastic interpolants: latent noise
-----------------------------------------

From :doc:`/api/gallery/flows/matching/plot_16_stochastic_interpolants`. Train the trigonometric interpolant with ``sigma=0`` and ``sigma=1``. How does the latent noise change the straightness and the Euler errors?

.. dropdown:: Solution

   .. doctest::

      >>> for sigma in (0.0, 1.0):
      ...     v = fl.TanhMLP([2, 64, 64, 2], time=True, rng=0)
      ...     _ = fl.fit_matching(v, xm, "trig", steps=600, batch=256, lr=5e-3, sigma=sigma, seed=0)
      ...     r = fl.steps_report(v, seed=1)
      ...     print(sigma, round(float(r.straightness), 2), np.round(r.error[:3], 2))
      ...
      0.0 0.01 [0.13 0.06 0.03]
      1.0 0.01 [0.12 0.06 0.03]

   Very little: the latent term :math:`\sigma t(1-t) z` vanishes at both ends, so it
   changes the intermediate marginals but not the coupling, and the learned ODE is about
   as straight either way. Albergo and Vanden-Eijnden's point for the noise is the
   stochastic sampler it enables (an SDE with the same marginals), not a straighter ODE.

17. OT-CFM: the batch size
--------------------------

From :doc:`/api/gallery/flows/matching/plot_17_ot_cfm`. How does minibatch OT depend on the batch size, and why does a batch of one recover independent flow matching?

.. dropdown:: Solution

   .. doctest::

      >>> gen = np.random.default_rng(0)
      >>> for b in (1, 16, 64):
      ...     ind = ot = 0.0
      ...     for _ in range(256 // b):
      ...         a, c = gen.normal(size=(b, 2)), xm[gen.integers(0, 2000, b)]
      ...         ind += ((a - c) ** 2).sum()
      ...         ot += ((a - fl.ot_pairing(a, c)) ** 2).sum()
      ...     print(b, round(ot / ind, 2))
      ...
      1 1.0
      16 0.21
      64 0.14
      >>> for b in (16, 64):
      ...     v = fl.TanhMLP([2, 64, 64, 2], time=True, rng=0)
      ...     _ = fl.fit_matching(v, xm, "otcfm", steps=300, batch=b, lr=5e-3, seed=0)
      ...     print(b, fl.steps_report(v, seed=1).straightness < 0.01)
      ...
      16 True
      64 True

   The ratio is the minibatch transport cost over the independent coupling's. A batch of
   one has a single permutation, the identity, so OT pairing does nothing; already at 16 it
   removes four fifths of the cost, and both 16 and 64 train a nearly straight field
   (the independent coupling's straightness is about 0.8). In 2D small batches are enough
   because the OT plan is smooth; in high dimensions the minibatch plan approximates the
   true one poorly, and the gain shrinks.

18. Logit-normal times: shifting the location
---------------------------------------------

From :doc:`/api/gallery/flows/matching/plot_18_logit_normal`. Train with ``time_loc=-1`` and ``time_loc=1``. Which half of the path does each emphasize, and which few-step samples suffer more?

.. dropdown:: Solution

   .. doctest::

      >>> z = np.random.default_rng(2).normal(size=(1000, 2))
      >>> for loc in (-1.0, 1.0):
      ...     t = fl.sample_times(100000, "logit_normal", loc=loc, seed=0)
      ...     v = fl.TanhMLP([2, 64, 64, 2], time=True, rng=0)
      ...     _ = fl.fit_matching(v, xm, "rectified", steps=600, batch=256, lr=5e-3, times="logit_normal", time_loc=loc, seed=0)
      ...     w = fl.sliced_wasserstein(fl.integrate(v, z, 8), xm[:1000])
      ...     print(loc, round(float((t > 0.5).mean()), 2), round(w, 2))
      ...
      -1.0 0.16 0.2
      1.0 0.84 0.16

   With :math:`x_t = (1 - t) x_0 + t x_1`, ``loc=-1`` puts 84% of the training times in
   the noise half and ``loc=1`` 84% in the data half. Near the noise the velocity is close
   to the data mean minus the noise, easy to learn; near the data it must resolve the moons.
   Starving the data end (``loc=-1``) costs more sample quality here, which is the same
   argument Esser et al. made for not wasting effort on the easy end.

19. Neural autoregressive flows: one unit
-----------------------------------------

From :doc:`/api/gallery/flows/autoregressive/plot_19_naf`. Show that a one-variable NAF with a single unit is an affine map, whatever its parameters, and that two units already bend it.

.. dropdown:: Solution

   .. doctest::

      >>> grid = np.linspace(-3, 3, 7)[:, None]
      >>> for units in (1, 2):
      ...     f = fl.NAF(1, hidden=[8], units=units, rng=0)
      ...     _ = fl.fit_flow(f, x[:, :1], steps=100, lr=0.02)
      ...     bend = np.abs(np.diff(f(grid).data[:, 0], n=2)).max()
      ...     print(units, bool(bend < 1e-9))
      ...
      1 True
      2 False

   With one unit the weight is 1, and the logit undoes the sigmoid:
   :math:`\operatorname{logit} \sigma(a x + b) = a x + b`. The second differences on an even
   grid vanish, and the model is a Gaussian. All the flexibility comes from mixing at least
   two sigmoids before the logit.

20. Likelihood and typicality: moving the narrow data
-----------------------------------------------------

From :doc:`/api/gallery/flows/foundations/plot_20_ood_likelihood`. A standard normal in 64 dimensions prefers data of half its standard deviation by 24 nats. How far must the narrow data be moved from the mean before the model stops preferring them?

.. dropdown:: Solution

   .. doctest::

      >>> cov = 0.25 * np.eye(64)
      >>> far = np.sqrt(np.trace(np.eye(64) - cov))
      >>> print(round(float(far), 2))
      6.93
      >>> direction = np.full(64, 1 / 8)
      >>> gaps = [fl.gaussian_likelihood_gap(np.eye(64), cov, s * far * direction) for s in (0, 1, 1.5)]
      >>> np.allclose(gaps, [24, 0, -30], rtol=1e-6, atol=1e-9)
      True

   A shift :math:`m` lowers the mean log-likelihood by :math:`|m|^2 / 2`, and the smaller
   spread raises it by :math:`\operatorname{tr}(I - \Sigma_q)/2`. They cancel at
   :math:`|m|^2 = \operatorname{tr}(I - \Sigma_q) = 48`, a distance of 6.9 in total but only
   0.87 standard deviations in each coordinate. At that distance the narrow data have exactly
   the mean likelihood of real samples, so a typicality test on the mean misses them too.

21. Dequantization: several draws in the logarithm
--------------------------------------------------

From :doc:`/api/gallery/flows/foundations/plot_21_dequantization`. Averaging the weights of several noise draws inside the logarithm gives a tighter bound. Check that it approaches the exact value.

.. dropdown:: Solution

   .. doctest::

      >>> k = np.clip(np.round(1.5 + x), 0, 3).astype(int)
      >>> f = fl.FlowSequence(fl.coupling_stack(2, 4, hidden=[32, 32], seed=0))
      >>> _ = fl.fit_dequantized(f, k, levels=4, steps=300)
      >>> exact = fl.discrete_log_prob(f, k, levels=4).mean()
      >>> for draws in (1, 4, 16):
      ...     bounds = [fl.dequantized_log_prob(f, k, 4, samples=draws, seed=i).data.mean() for i in range(5)]
      ...     print(draws, round(float(exact - np.mean(bounds)), 2))
      ...
      1 0.07
      4 0.02
      16 0.0

   The average weight is an unbiased estimate of :math:`P(x)`, and the logarithm is concave,
   so the expected bound lies below :math:`\log P(x)` by roughly half the relative variance of
   that average. The variance falls as one over the number of draws, and so does the gap. This
   is how Flow++ reports its test likelihoods; training uses a single draw.

22. Augmented neural ODEs: order on the line
--------------------------------------------

From :doc:`/api/gallery/flows/continuous/plot_22_augmented_ode`. Check that an untrained plain ODE on the line already preserves order, and compute the smallest error it can reach on :math:`x \mapsto -x`.

.. dropdown:: Solution

   .. doctest::

      >>> grid = np.linspace(-1, 1, 64)[:, None]
      >>> plain = fl.AugmentedODE(1, extra=0, hidden=[32, 32], rng=0)
      >>> bool((np.diff(plain(grid).data[:, 0]) > 0).all())
      True
      >>> print(round(float(np.mean(grid**2)), 3))
      0.344

   Two solutions that start at different points never meet, so the map is increasing for any
   weights. For an increasing :math:`f` and a symmetric grid,
   :math:`\langle f(x), -x \rangle \le 0`, hence
   :math:`\langle (f(x) + x)^2 \rangle = \langle f^2 \rangle + 2 \langle x f \rangle +
   \langle x^2 \rangle \ge \langle x^2 \rangle`. The limit 0.344 is approached by squeezing
   everything to zero, and that is what the trained plain model does.

23. Residual Flows: the cost of no bias
---------------------------------------

From :doc:`/api/gallery/flows/continuous/plot_23_residual_flows`. How many terms does the roulette compute on average, and what is left of the bias?

.. dropdown:: Solution

   .. doctest::

      >>> J = np.diag([0.5, -0.3])
      >>> exact = np.log(1.5 * 0.7)
      >>> copies = nn.Tensor(np.tile(J, (100000, 1, 1)))
      >>> for p in (0.5, 0.25):
      ...     terms = np.random.default_rng(0).geometric(p, size=100000)
      ...     draws = fl.russian_roulette_log_det(copies, p=p, kept=1, seed=0).data
      ...     error = draws.std() / np.sqrt(len(draws))
      ...     print(p, round(float(terms.mean()), 1), round(float(draws.std()), 2), bool(abs(draws.mean() - exact) < 4 * error))
      ...
      0.5 2.0 0.16 True
      0.25 4.0 0.09 True

   The number of terms is ``kept - 1`` plus a geometric variable, so :math:`1/p` on average
   with ``kept=1``. Nothing is left of the bias: each term is reached with probability
   :math:`P(N \ge k)` and divided by it. What remains is noise, and stopping less often buys
   less of it for more terms.

24. Flows on the sphere: a divergence
-------------------------------------

From :doc:`/api/gallery/flows/matching/plot_24_tori_spheres`. The constant field :math:`(0, 0, 1)`, projected onto the sphere, flows from the south pole to the north pole. What is its divergence?

.. dropdown:: Solution

   .. doctest::

      >>> def field(y):
      ...     u = y / np.linalg.norm(y, axis=1, keepdims=True)
      ...     return np.array([0, 0, 1]) - u * u[:, 2:]
      ...
      >>> points = fl.uniform_sphere(100, seed=0)
      >>> h = 1e-5
      >>> div = sum((field(points + h * e) - field(points - h * e)) @ e for e in np.eye(3)) / (2 * h)
      >>> np.allclose(div, -2 * points[:, 2], rtol=1e-6, atol=1e-8)
      True

   The divergence on the sphere is :math:`-2z`. Extending the field to be constant along each
   radius makes it equal to the ordinary divergence in :math:`\mathbb{R}^3`, which finite
   differences give. It is positive in the south, where the flow spreads out from the pole,
   negative in the north, where it gathers, and averages to zero, as it must on a closed
   surface: the total mass is conserved.

25. Equivariant flows: the centre of mass
-----------------------------------------

From :doc:`/api/gallery/flows/continuous/plot_25_equivariant_flows`. Check that the flow never moves the centre of mass, and say why the density is not defined on all configurations.

.. dropdown:: Solution

   .. doctest::

      >>> flow = fl.EquivariantFlow(4)
      >>> gen = np.random.default_rng(0)
      >>> for w in flow.parameters():
      ...     w.data = 0.1 * gen.normal(size=w.data.shape)
      ...
      >>> q = gen.normal(size=(50, 4, 2)) + [3.0, 1.0]
      >>> z = flow(q.reshape(50, 8)).data.reshape(50, 4, 2)
      >>> np.allclose(z.mean(axis=1), q.mean(axis=1), rtol=1e-6)
      True
      >>> np.allclose(z, q, rtol=1e-6)
      False

   The force of :math:`j` on :math:`i` is minus the force of :math:`i` on :math:`j`, so the
   velocities sum to zero. A density that is unchanged by every translation would be constant
   along the centre of mass, and no such function has a finite integral over all of
   :math:`\mathbb{R}^{ND}`. Fixing the centre of mass at the origin leaves
   :math:`(N - 1) D` coordinates, and there the density is normalized.
