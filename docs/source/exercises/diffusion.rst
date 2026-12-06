Exercises: generativeaikit.diffusion
====================================

.. include:: /_generated/nav/diffusion.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build, so its code is known to work. The problems
follow the order of :doc:`the history page </history/diffusion_breakthroughs>`.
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
