Exercises: generativeaikit.diffusion
====================================

.. include:: /_generated/nav/diffusion.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build, so its code is known to work. Problems 1 to 8
and 9 to 15 each follow the order of
:doc:`the history page </history/diffusion_breakthroughs>`.
They use the exact mixture or a bundled checkpoint and each runs in under a
second; the exercises that need training are left to the notebooks.

.. testsetup:: *

   from generativeaikit import neural as nn

   df = generativeaikit.diffusion
   a = 2 * np.pi * np.arange(8) / 8
   ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)

1. Diffusion probabilistic models: the prior term
-------------------------------------------------

From :doc:`/api/gallery/diffusion/sampling/plot_04_sohl_dickstein`. For the
Gaussian data compute the prior term :math:`L_T` of the bound for
``linear_schedule(200, 1e-3, b)`` with ``b`` in ``0.01, 0.02, 0.05``, and
explain the trend.

.. dropdown:: Solution

   .. doctest::

      >>> g = df.GaussianMixture(np.zeros((1, 2)), np.ones(1), 1.0)
      >>> x = g.sample(2000, 0)[0]
      >>> for b in (0.01, 0.02, 0.05):
      ...     s = df.linear_schedule(200, 1e-3, b)
      ...     var = df.gaussian_reverse_variance(s, 1.0)
      ...     bound = df.variational_bound(df.mixture_eps(g, s), x, s, np.random.default_rng(0), var)
      ...     print(b, round(float(s.alpha_bars[-1]), 4), round(float(bound.prior), 4))
      0.01 0.3316 0.3994
      0.02 0.1207 0.1274
      0.05 0.0056 0.0055

   :math:`L_T = \mathrm{KL}(q(x_T \mid x_0) \,\|\, N(0, I))` measures how much
   signal is left at the last step, and it falls with :math:`\bar\alpha_T`.
   With ``b = 0.01`` a third of the signal survives 200 steps and the bound
   pays 0.4 nats for it. The prior term is the one part of the bound that no
   network can reduce, which is why schedules are chosen to end near pure noise.

2. DDIM: interpolating through latents
--------------------------------------

From :doc:`/api/gallery/diffusion/sampling/plot_07_ddim`. Invert two points
from different modes, sample from spherical interpolations of their latents,
and check whether the intermediate samples land on the ring.

.. dropdown:: Solution

   .. doctest::

      >>> base = df.linear_schedule(1000)
      >>> eps, sub = df.mixture_eps(ring, base), df.respace(base, 100)
      >>> z0, z1 = df.ddim_invert(eps, ring.means[[0, 3]], sub).x
      >>> omega = np.arccos(z0 @ z1 / np.linalg.norm(z0) / np.linalg.norm(z1))
      >>> lam = np.linspace(0, 1, 9)[:, None]
      >>> slerp = (np.sin((1 - lam) * omega) * z0 + np.sin(lam * omega) * z1) / np.sin(omega)
      >>> np.linalg.norm(df.ddim_sample(eps, slerp, sub).x, axis=1).round(2)
      array([2.02, 1.98, 2.  , 2.01, 1.91, 2.01, 2.  , 1.98, 2.02])
      >>> linear = (1 - lam) * z0 + lam * z1
      >>> np.linalg.norm(df.ddim_sample(eps, linear, sub).x, axis=1).round(2)
      array([2.02, 1.94, 1.84, 1.8 , 1.67, 1.8 , 1.84, 1.94, 2.02])

   With spherical interpolation every sample has a radius near 2, so it lands
   on the ring. Linear interpolation shrinks the latent's norm, since the
   midpoint of two independent Gaussian vectors has variance 1/2, and the
   samples fall inside the ring. A latent off the typical shell of
   :math:`N(0, I)` is not a typical starting point for the sampler.

3. Improved DDPM: which fixed variance?
---------------------------------------

From :doc:`/api/gallery/diffusion/sampling/plot_09_improved`. Repeat the
variance comparison for data :math:`N(0, I)` and :math:`N(0, 0.01 I)` with
25 cosine steps. Which fixed choice is better in each case, and what is the
optimal :math:`v`?

.. dropdown:: Solution

   .. doctest::

      >>> cos = df.cosine_schedule(1000)
      >>> sub = df.respace(cos, 25)
      >>> for var in (1.0, 0.01):
      ...     g = df.GaussianMixture(np.zeros((1, 2)), np.ones(1), var**0.5)
      ...     x, eps = g.sample(2000, 0)[0], df.mixture_eps(g, cos)
      ...     v = df.optimal_interpolation(sub, df.gaussian_reverse_variance(sub, var))
      ...     totals = [
      ...         round(df.variational_bound(eps, x, sub, np.random.default_rng(1), k).total, 3)
      ...         for k in ("beta", "posterior")
      ...     ]
      ...     print(var, totals, round(float(v[1:].mean()), 3))
      1.0 [2.767, 4.805] 1.0
      0.01 [-1.104, -1.459] 0.063

   Ho et al. observed that :math:`\beta_t` is optimal for :math:`x_0 \sim
   N(0, I)` and :math:`\tilde\beta_t` for :math:`x_0` at a single point. The
   exact optimum agrees: for unit-variance data :math:`v = 1` (all
   :math:`\beta_t`), and for nearly deterministic data :math:`v` falls to
   0.06, close to :math:`\tilde\beta_t`. Real data sits between the two,
   which is why Nichol and Dhariwal learn :math:`v`.

4. Classifier guidance between two classes
------------------------------------------

From :doc:`/api/gallery/diffusion/guidance/plot_10_classifier_guidance`.
Guide with the average of the gradients for modes 0 and 1. Where do the
samples go for large scales?

.. dropdown:: Solution

   .. doctest::

      >>> s = df.linear_schedule(200, 1e-3, 0.05)
      >>> sub, eps = df.respace(s, 50), df.mixture_eps(ring, s)
      >>> g0, g1 = df.exact_classifier_grad(ring, s, 0), df.exact_classifier_grad(ring, s, 1)
      >>> both = lambda x, t: 0.5 * (g0(x, t) + g1(x, t))
      >>> for scale in (1.0, 5.0, 20.0):
      ...     guided = df.classifier_guided_eps(eps, both, scale, s)
      ...     x = df.ddpm_sample(guided, (2000, 2), sub, np.random.default_rng(1)).x
      ...     nearest = np.linalg.norm(x[:, None] - ring.means[None], axis=2).argmin(1)
      ...     share = np.bincount(nearest, minlength=8)[:3] / 2000
      ...     print(scale, share.round(2), round(float(np.linalg.norm(x.mean(0))), 2))
      1.0 [0.51 0.49 0.  ] 1.85
      5.0 [0.5 0.5 0. ] 1.91
      20.0 [0.49 0.51 0.  ] 2.36

   The samples do not go between the classes. The averaged gradient is that
   of :math:`\tfrac12(\log p(0 \mid x) + \log p(1 \mid x))`, whose peaks sit
   on the two modes, so each sample commits to one of them and the classes
   split half and half. At large scales the guidance overshoots: the mean of
   the samples moves out past radius 2, away from the other six modes,
   instead of into the gap between modes 0 and 1.

5. D3PM: copying or generating?
-------------------------------

From :doc:`/api/gallery/diffusion/text/plot_11_d3pm`. Count how many of the
balanced D3PM samples appear verbatim in the training strings,
``generativeaikit.datasets.dyck(4096, 2, 12, seed=0)``.

.. dropdown:: Solution

   .. doctest::

      >>> net = df.TokenDenoiser(5, 4, length=12, d=32, layers=2, heads=4, rng=0)
      >>> net.load_state_dict(df.checkpoint_state("d3pm"))
      >>> process, rng = df.absorbing_process(4, 20), np.random.default_rng(0)
      >>> samples = df.d3pm_sample(df.model_x0_probs(net, 20), process, (500, 12), rng)
      >>> train = {tuple(r) for r in generativeaikit.datasets.dyck(4096, 2, 12, seed=0).tokens}
      >>> valid = samples[df.dyck_valid(samples)]
      >>> len(valid), sum(tuple(r) in train for r in valid), len({tuple(r) for r in valid})
      (217, 71, 210)
      >>> round(len(train) / (132 * 64), 3)
      0.386

   There are :math:`C_6 \cdot 2^6 = 8448` balanced strings of length 12 over
   two bracket types, and the training set holds 3264 of them (38.6%). Of the
   balanced samples 71 of 217 (33%) are training strings, no more than for a
   string drawn at random from all 8448, and 210 are distinct. The model has
   learned the grammar, not the training set.

6. Elucidating the design space: sweeping rho
---------------------------------------------

From :doc:`/api/gallery/diffusion/fast/plot_14_edm`. With the exact denoiser
and 8 Heun steps, sweep :math:`\rho`. Where is the error lowest?

.. dropdown:: Solution

   .. doctest::

      >>> exact = lambda x, sigma: ring.denoise(x, 1.0, sigma)
      >>> z = 20.0 * np.random.default_rng(0).standard_normal((1000, 2))
      >>> ref = df.edm_sample(exact, z, df.karras_sigmas(500, 0.002, 20.0)).x
      >>> for rho in (1, 3, 5, 7, 10, 15):
      ...     sigmas = df.karras_sigmas(8, 0.002, 20.0, rho)
      ...     out = df.edm_sample(exact, z, sigmas, solver="heun").x
      ...     print(rho, round(float(np.abs(out - ref).mean()), 4))
      1 0.6008
      3 0.1115
      5 0.1058
      7 0.1183
      10 0.1296
      15 0.1403

   :math:`\rho = 1` spaces the levels uniformly and wastes most steps at
   large :math:`\sigma`, where the trajectory is almost straight. The error
   is lowest near :math:`\rho = 5` and changes little between 3 and 10, so
   the paper's :math:`\rho = 7` (tuned on images) is close to optimal here
   too.

7. Diffusion transformers: adaLN-Zero at initialization
-------------------------------------------------------

From :doc:`/api/gallery/diffusion/images/plot_16_dit`. Show that every block
of a fresh ``TinyDiT`` is the identity, so the untrained network ignores the
class label, while the trained one does not.

.. dropdown:: Solution

   .. doctest::

      >>> dit = df.TinyDiT(3, 16, patch=2, d=48, layers=3, heads=4, n_classes=4, rng=0)
      >>> h = nn.Tensor(np.random.default_rng(0).standard_normal((2, 64, 48)))
      >>> c = dit.cond(np.array([0.3, 0.7]), np.array([0, 3]))
      >>> all(np.allclose(block(h, c).data, h.data) for block in dit.blocks)
      True
      >>> x = nn.Tensor(np.random.default_rng(1).standard_normal((4, 3, 16, 16)))
      >>> def label_effect(net):
      ...     with nn.no_grad():
      ...         out = [net(x, np.full(4, 0.5), np.full(4, k)).data for k in range(4)]
      ...     return max(float(np.abs(o - out[0]).max()) for o in out)
      >>> label_effect(dit)
      0.0
      >>> dit.load_state_dict(df.checkpoint_state("dit"))
      >>> label_effect(dit) > 0.1
      True

   The gates :math:`\alpha(c)` and the output layer start at zero, so each
   residual branch adds nothing and the network outputs zero whatever the
   label. Training opens the gates. The label then reaches the output only
   through the regressed scale, shift and gate.

8. Cola DLM: interpolating in latent space
------------------------------------------

From :doc:`/api/gallery/diffusion/text/plot_19_cola`. Interpolate linearly
between the latents of two held-out strings and decode eleven points. How
many intermediate strings are balanced?

.. dropdown:: Solution

   .. doctest::

      >>> state = df.checkpoint_state("cola")
      >>> vae = df.TextVAE(4, 12, latent=16, hidden=128, rng=0)
      >>> vae.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("vae.")})
      >>> held = generativeaikit.datasets.dyck(2, 2, 12, seed=7).tokens
      >>> za, zb = df.encode_latents(vae, held)
      >>> lam = np.linspace(0, 1, 11)[:, None]
      >>> decoded = df.decode_latents(vae, (1 - lam) * za + lam * zb)
      >>> df.dyck_valid(decoded).astype(int).tolist()
      [1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]
      >>> bool((decoded[0] == held[0]).all() and (decoded[-1] == held[1]).all())
      True

   The end points decode back to the two strings, and five of the nine
   intermediate points are balanced, the ones near either end. The middle of
   the line falls between the clusters the VAE uses for valid strings. A
   prior is needed to sample latents, which is why decoding moment-matched
   Gaussian latents gives far fewer balanced strings than the diffusion prior.

9. Tweedie's formula: rare counts
---------------------------------

From :doc:`/api/gallery/diffusion/score/plot_20_tweedie`. Robbins' estimate is
noisy where few units share a count. Compare its squared error with the exact
posterior mean's on the units with a count of 8 or more.

.. dropdown:: Solution

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> means = rng.gamma(2.0, 1.0, 20000)
      >>> counts = rng.poisson(means)
      >>> robbins, bayes = df.robbins_estimate(counts), (counts + 2) / 2
      >>> def error(estimate, rows):
      ...     return float(np.mean((estimate[rows] - means[rows]) ** 2))
      >>> rare = counts >= 8
      >>> int(rare.sum())
      420
      >>> print(f"{error(robbins, rare):.2f} against {error(bayes, rare):.2f}")
      5.34 against 2.82
      >>> print(f"{error(robbins, ~rare):.2f} against {error(bayes, ~rare):.2f}")
      0.98 against 0.97

   The error on the rare counts is nearly twice the best possible, while on the other
   counts the two agree. The estimate is a ratio of two histogram bins, and here the bins
   hold few units. Diffusion models have the same weakness: a score is poorly known where
   there is little data.

10. Variational diffusion: the endpoints
----------------------------------------

From :doc:`/api/gallery/diffusion/sampling/plot_23_vdm`. The continuous loss depends
on the endpoints. Lower ``gamma_max`` from 10 to 0 in
:func:`~generativeaikit.diffusion.linear_gamma`: which of the three terms of
the bound now grows?

.. dropdown:: Solution

   .. doctest::

      >>> x0 = ring.sample(4000, 0)[0]
      >>> def terms(gamma_max):
      ...     g = df.linear_gamma(-10, gamma_max)
      ...     alpha, sigma = df.gamma_scales(gamma_max)
      ...     prior = 0.5 * (alpha**2 * (x0**2).sum(1) + 2 * (sigma**2 - 1 - np.log(sigma**2)))
      ...     loss = df.vdm_loss(ring.denoise, x0, g, np.random.default_rng(0))
      ...     return prior.mean(), loss.mean()
      >>> for gamma_max in (10, 0):
      ...     print("prior {:.2f}, diffusion {:.1f}".format(*terms(gamma_max)))
      prior 0.00, diffusion 8.9
      prior 1.21, diffusion 7.7

   The prior term grows. At :math:`\gamma = 0` half of the variance is still signal, so
   :math:`z_1` is not a standard Gaussian. The diffusion loss falls by about as much, because
   the integral stops earlier, and the bound hardly changes with an exact denoiser. Sampling
   is what suffers, since it starts from the wrong distribution. The reconstruction term
   depends only on ``gamma_min``.

11. Inverse problems: the step size of DPS
------------------------------------------

From :doc:`/api/gallery/diffusion/guidance/plot_22_inverse_problems`. Set ``scale=0.5`` in
:func:`~generativeaikit.diffusion.dps_sample`: what happens to the error on the
measurement and to the fraction of samples on the two modes?

.. dropdown:: Solution

   .. doctest::

      >>> s = df.linear_schedule(200, 5e-4, 0.1)
      >>> y, A = np.full((300, 1), np.sqrt(2)), np.array([[1.0, 0.0]])
      >>> for scale in (0.1, 0.5):
      ...     x = df.dps_sample(df.mixture_eps(ring, s), y, A, s, np.random.default_rng(0), scale=scale)
      ...     near = np.linalg.norm(x[:, None] - ring.means, axis=2).min(1) < 3 * ring.std
      ...     print(f"error {np.abs(x @ A.T - y).mean():.1f}, near a mode {near.mean():.0%}")
      error 0.1, near a mode 100%
      error 0.5, near a mode 79%

   Both get worse. The correction has a fixed length, whatever the size of the misfit, so a
   large step jumps over the measurement and back. The last steps, where the noise is small,
   can no longer repair it. The scale has to be tuned for each problem.

12. DPM-Solver: what DDIM would need
------------------------------------

From :doc:`/api/gallery/diffusion/fast/plot_21_dpm_solver`. How many DDIM steps does it take
to match the error of DPM-Solver++(2M) with 24 evaluations?

.. dropdown:: Solution

   .. doctest::

      >>> sde = df.VPSDE()
      >>> score = df.mixture_score(ring, sde)
      >>> start = np.random.default_rng(0).standard_normal((500, 2))
      >>> reference = df.dpm_solver_sample(score, sde, start, 400, order=3).x
      >>> def error(samples):
      ...     return float(np.sqrt(np.mean(np.sum((samples.x - reference) ** 2, axis=1))))
      >>> target = error(df.dpm_solver_pp_sample(score, sde, start, 24))
      >>> print(f"{target:.3f}")
      0.015
      >>> [n for n in (24, 48, 96, 120)
      ...  if error(df.dpm_solver_sample(score, sde, start, n, order=1)) < target]
      [120]

   About 110, more than four times as many. DDIM is of order one: its error halves when the
   steps double, so it falls from 0.071 at 24 steps to 0.017 at 96. The second-order solver
   divides its error by about four instead.

13. ControlNet: how training starts
-----------------------------------

From :doc:`/api/gallery/diffusion/guidance/plot_25_controlnet`. If every joining layer starts
at zero, how does training ever start? Find which parameters of a new network
have a nonzero gradient at the first step.

.. dropdown:: Solution

   .. doctest::

      >>> net = df.ControlNet(df.ScoreMLP(2, 32, depth=2, rng=0), cond_dim=2)
      >>> s = df.linear_schedule(200, 1e-3, 0.05)
      >>> x0, labels = ring.sample(256, 0)
      >>> def controlled(x, t, y=None):
      ...     return net(x, t, cond=ring.means[labels] / 2)
      >>> df.ddpm_loss(controlled, x0, s, np.random.default_rng(0)).backward()
      >>> [name for name, p in net.named_parameters() if np.abs(p.grad).max() > 0]
      ['zero_out.0.weight', 'zero_out.0.bias', 'zero_out.1.weight', 'zero_out.1.bias']

   Only the joining layers. For :math:`h = Zg` the gradient of :math:`Z` is proportional to
   :math:`g`, which is not zero, while the gradient of :math:`g` is proportional to :math:`Z`,
   which is. After one step :math:`Z` has moved, and the copy starts to learn too.

14. Masked text diffusion: one step
-----------------------------------

From :doc:`/api/gallery/diffusion/text/plot_24_masked_text_diffusion`. With one step, every
position is drawn from its own marginal. Compute from ``dyck`` the probability
that the result is balanced, and compare it with the sampler.

.. dropdown:: Solution

   .. doctest::

      >>> from itertools import product
      >>> every = np.array(list(product((0, 1), repeat=8)))
      >>> dyck = every[df.dyck_valid(every)]
      >>> p = dyck.mean(0)  # probability of a closing bracket at each position
      >>> exact = np.where(dyck == 1, p, 1 - p).prod(axis=1).sum()
      >>> print(f"{exact:.3f}")
      0.286
      >>> logits = df.exact_logits(dyck, np.ones(14) / 14, vocab=3, mask_id=2)
      >>> x = df.mdlm_sample(logits, 5000, 8, 2, steps=1, rng=np.random.default_rng(0))
      >>> bool(np.isclose(df.dyck_valid(x).mean(), exact, rtol=1e-6, atol=0.03))
      True

   The first bracket always opens and the last always closes, so those two are right. The six
   in between are drawn independently, and match each other only by chance. More steps let
   each token depend on the ones already revealed.

15. Distribution matching: the fixed point
------------------------------------------

From :doc:`/api/gallery/diffusion/fast/plot_26_dmd`. The gradient compares two
denoisers. What is it, on average, when the fake model equals the real one? Check
with :func:`~generativeaikit.diffusion.dmd_gradient`.

.. dropdown:: Solution

   .. doctest::

      >>> def real(z, t):
      ...     alpha, sigma = np.cos(np.pi * t / 2), np.sin(np.pi * t / 2)
      ...     return ring.denoise(z, alpha, sigma)
      >>> x = ring.sample(500, 0)[0]
      >>> gradient = df.dmd_gradient(x, real, real, np.random.default_rng(0))
      >>> bool(np.allclose(gradient, 0, rtol=1e-6, atol=1e-12))
      True

   It is zero for every point, not only on average. Both denoisers see the same noised point,
   so the noise cancels, and the generator stops moving once its distribution is right. In
   practice the fake model lags behind the generator, which is why it is updated at every step.
