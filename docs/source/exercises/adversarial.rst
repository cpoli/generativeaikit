Exercises: generativeaikit.adversarial
======================================

.. include:: /_generated/nav/adversarial.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build, so its code is known to work. The problems
follow the order of :doc:`the history page </history/adversarial_breakthroughs>`;
the image exercises take a minute or more each and are left to the notebooks.

.. testsetup:: *

   from generativeaikit import neural as nn

   adv = generativeaikit.adversarial

1. Predictability minimization: three factors
---------------------------------------------

From :doc:`/api/gallery/adversarial/foundations/plot_01_predictability_minimization`.
Use ``adv.factor_patterns(3, 8)`` and ``code_dim=3``. Does predictability
minimization still find a factorial code of eight corners? Compare
``adv.multi_information`` for ``weight`` 0 and 0.1.

.. dropdown:: Solution

   .. doctest::

      >>> x = adv.factor_patterns(3, 8, seed=0)
      >>> for weight in (0.0, 0.1):
      ...     run = adv.predictability_minimization(x, code_dim=3, steps=800, weight=weight, seed=3)
      ...     corners = {tuple((c > 0.5).astype(int)) for c in run.codes}
      ...     print(weight, round(adv.multi_information(run.codes), 3), len(corners))
      0.0 0.454 6
      0.1 0.159 7

   The predictors cut the multi-information of the code by about two thirds,
   but in 800 steps the code reaches only seven of the eight corners, so it
   is not yet factorial (that needs zero multi-information and all eight).
   With two factors the four corners were found exactly. Each extra factor
   doubles the number of patterns the encoder must spread apart while three
   predictors push back, so the game needs more steps or a larger predictor
   weight to settle.

2. f-GAN: the optimal KL critic
-------------------------------

From :doc:`/api/gallery/adversarial/foundations/plot_05_f_gan`.
For the KL row the optimal critic is :math:`T^*(x) = 1 + \log p(x)/q(x)`,
here :math:`x + 1/2` for :math:`P = N(1, 1)` and :math:`Q = N(0, 1)`. Train a
critic with ``adv.variational_bound`` yourself and compare its output with
this line on :math:`[-2, 3]`.

.. dropdown:: Solution

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> T = nn.MLP([1, 16, 16, 1], activation="tanh", rng=0)
      >>> opt = nn.Adam(T.parameters(), lr=2e-2)
      >>> for _ in range(300):
      ...     xp = nn.Tensor(rng.normal(1.0, 1.0, (256, 1)))
      ...     xq = nn.Tensor(rng.normal(0.0, 1.0, (256, 1)))
      ...     loss = -adv.variational_bound(T(xp), T(xq), "kl")
      ...     opt.zero_grad()
      ...     loss.backward()
      ...     opt.step()
      >>> grid = np.linspace(-2, 3, 11)[:, None]
      >>> with nn.no_grad():
      ...     t = adv.output_activation(T(nn.Tensor(grid)).data, "kl").ravel()
      >>> print(np.round(t, 1))
      [-1.8 -1.4 -0.9 -0.3  0.3  0.8  1.4  1.9  2.5  2.9  3.3]
      >>> print(grid.ravel() + 0.5)
      [-1.5 -1.  -0.5  0.   0.5  1.   1.5  2.   2.5  3.   3.5]

   Between :math:`-1` and :math:`2.5`, where both distributions have their
   mass, the critic follows the line to within about 0.1. At the edges it
   bends away: few samples land there, and tanh units saturate, so the bound
   gains little from getting those values right. The variational estimate
   is a lower bound precisely because the critic is only right where the
   samples are.

3. WGAN: how clipping sets the Lipschitz constant
-------------------------------------------------

From :doc:`/api/gallery/adversarial/dynamics/plot_08_wgan`.
Repeat the estimates with ``clip`` 0.01, 0.05 and 0.5. How does the implied
:math:`K` depend on :math:`c` for this two-hidden-layer critic, and why?

.. dropdown:: Solution

   .. doctest::

      >>> q = lambda rng, n: rng.normal(0.0, 1.0, (n, 1))
      >>> p = lambda rng, n: rng.normal(1.0, 1.0, (n, 1))
      >>> for c in (0.01, 0.05, 0.5):
      ...     K = adv.estimate_wasserstein(p, q, steps=300, constraint="weight_clip", clip=c, seed=0).estimate
      ...     print(c, f"{K:.3g}", round(K / c**3))
      0.01 0.000156 156
      0.05 0.0264 211
      0.5 20.5 164

   Here :math:`W_1 = 1`, so the estimate is :math:`K` itself, and
   :math:`K / c^3` stays within a factor of 1.4 while :math:`c` grows fifty
   times: :math:`K \propto c^3`. The critic has three weight matrices and
   every entry is at most :math:`c`, so its slope is at most
   :math:`c^3` times the product of the widths; the clipped weights sit at
   :math:`\pm c`, so the bound is nearly attained. At :math:`c = 0.5` the
   "Wasserstein estimate" is 20: clipping fixes some :math:`K`, never
   :math:`K = 1`, which is why WGAN only recovers :math:`W_1` up to scale.

4. TTUR: the largest stable step
--------------------------------

From :doc:`/api/gallery/adversarial/dynamics/plot_10_ttur`.
For the quadratic game, find the largest step size ``lr`` at which
simultaneous updates with ratio 4 still converge, and compare it with the
bound :math:`\mathrm{lr} < 2 |\mathrm{Re}\,\lambda| / |\lambda|^2` for each
eigenvalue :math:`\lambda` of :math:`J`.

.. dropdown:: Solution

   .. doctest::

      >>> lam = np.linalg.eigvals(adv.quadratic_game_jacobian(1.0, 2.0, 0.5, 4.0))
      >>> print(np.round(lam, 3))
      [-0.5+3.708j -0.5-3.708j]
      >>> bound = min(2 * abs(l.real) / abs(l) ** 2 for l in lam)
      >>> round(float(bound), 4)
      0.0714
      >>> for lr in (0.07, 0.071, 0.072, 0.075):
      ...     d = adv.quadratic_game(1.0, 1.0, steps=2000, lr=lr, ratio=4.0).distance[-1]
      ...     print(lr, f"{d:.3g}")
      0.07 0.507
      0.071 0.832
      0.072 2.53
      0.075 69.9

   A simultaneous step multiplies each eigencomponent by
   :math:`1 + \mathrm{lr}\,\lambda`, which shrinks only if
   :math:`|1 + \mathrm{lr}\,\lambda|^2 = 1 + 2\,\mathrm{lr}\,\mathrm{Re}\,\lambda
   + \mathrm{lr}^2 |\lambda|^2 < 1`, i.e. below the bound
   :math:`1/14 \approx 0.0714`. The runs agree: 0.071 still shrinks from
   :math:`\sqrt 2`, 0.072 grows. The faster discriminator makes the
   equilibrium stable (negative real parts) but also enlarges the imaginary
   parts, so the step size must fall: a time-scale ratio is no licence to
   raise both rates.

5. Spectral normalization: how fast power iteration converges
-------------------------------------------------------------

From :doc:`/api/gallery/adversarial/dynamics/plot_14_spectral_norm`.
Run :func:`~generativeaikit.adversarial.power_iteration` on a matrix whose two
largest singular values are 1 and 0.9, and on one where they are 1 and 0.5.
How many iterations does each need for three correct digits, and why?

.. dropdown:: Solution

   .. doctest::

      >>> U, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(6, 6)))
      >>> V, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(6, 6)))
      >>> for s2 in (0.9, 0.5):
      ...     W = U @ np.diag([1.0, s2, 0.3, 0.2, 0.1, 0.05]) @ V.T
      ...     sigma = lambda k: adv.power_iteration(W, iterations=k).sigma
      ...     print(s2, next(k for k in range(1, 200) if abs(sigma(k) - 1) < 5e-4))
      0.9 9
      0.5 3

   Each iteration multiplies the unwanted component of :math:`v` by
   :math:`(\sigma_2/\sigma_1)^2`, and the estimate
   :math:`u^\top W v` is quadratic in that error, so the error in
   :math:`\sigma` shrinks roughly like :math:`(\sigma_2/\sigma_1)^{4k}`. A gap
   of 0.9 needs about three times the iterations of a gap of 0.5. In
   training, spectral normalization runs one iteration per step but keeps
   :math:`u` between steps, so the slowly changing weights let the estimate
   converge over many steps.

6. R1 and the Dirac-GAN: the best penalty
-----------------------------------------

From :doc:`/api/gallery/adversarial/dynamics/plot_15_r1_dirac_gan`.
For the Dirac-GAN with R1 and simultaneous steps of size :math:`h`, find the
:math:`\gamma` that makes convergence fastest, first from the eigenvalues
of :math:`I + hJ` and then by running :func:`~generativeaikit.adversarial.dirac_gan`.

.. dropdown:: Solution

   .. doctest::

      >>> h, gammas = 0.1, np.linspace(0, 3, 301)
      >>> rate = [max(abs(np.linalg.eigvals(np.eye(2) + h * adv.dirac_jacobian(g)))) for g in gammas]
      >>> float(gammas[int(np.argmin(rate))]), round(float(min(rate)), 4)
      (1.0, 0.95)
      >>> for g in (0.5, 1.0, 1.5):
      ...     print(g, round(float(adv.dirac_gan(1.0, 1.0, steps=100, lr=h, gamma=g).distance[-1]), 3))
      0.5 0.099
      1.0 0.038
      1.5 0.163

   For :math:`\gamma < 1` the eigenvalues are complex and
   :math:`|1 + h\lambda|^2 = 1 - h\gamma + h^2/4` falls as :math:`\gamma`
   grows. For :math:`\gamma > 1` they are real and the slower one,
   :math:`(-\gamma + \sqrt{\gamma^2 - 1})/2`, moves back towards 0: too much
   penalty makes the discriminator so sluggish that the generator gets no
   signal. The best is critical damping, :math:`\gamma = 2 f'(0) = 1`, with
   rate :math:`1 - h/2 = 0.95` per step, and the runs agree: 100 steps at
   :math:`\gamma = 1` end closest to the equilibrium.
