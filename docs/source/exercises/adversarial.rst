Exercises: generativeaikit.adversarial
======================================

.. include:: /_generated/nav/adversarial.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build, so its code is known to work. The problems
follow the order of :doc:`the history page </history/adversarial_breakthroughs>`;
exercises that train an image generator take a minute or more each and are
left to the notebooks.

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

2. Domain-adversarial training: when the classes are not balanced
-----------------------------------------------------------------

From :doc:`/api/gallery/adversarial/foundations/plot_20_domain_adversarial`.
Aligning the two feature distributions assumes that the classes are equally
frequent in both domains. Keep the target unrotated, but remove 90% of one of
its classes. Does adaptation still help?

.. dropdown:: Solution

   .. doctest::

      >>> from generativeaikit import datasets
      >>> source = datasets.moons(600, seed=10)
      >>> target = datasets.moons(1200, seed=50)
      >>> keep = (target.labels == 0) | (np.random.default_rng(0).uniform(size=1200) < 0.1)
      >>> accuracy = {}
      >>> for strength in (0.0, 1.0):
      ...     fit = adv.train_domain_adversarial(
      ...         source.x, source.labels, target.x[keep], strength=strength, steps=1500, seed=0
      ...     )
      ...     accuracy[strength] = np.mean(fit.predict(target.x[keep]) == target.labels[keep])
      >>> bool(accuracy[0.0] > 0.99), bool(accuracy[1.0] < accuracy[0.0])
      (True, True)

   No: it hurts a little. The target is drawn from the same two moons, so the
   source classifier is already right on nearly every point and there is nothing
   to gain. Yet the domain classifier can still tell the domains apart by how
   often each class occurs. The only way to hide that is to move some points of
   the common class to where the source has the rare one. Over four seeds the
   accuracy fell from at least 99.5% to between 97% and 99%. Equal feature
   distributions are not evidence of a good classifier when the class
   frequencies differ.

3. f-GAN: the optimal KL critic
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

4. Least-squares GAN: the targets 0, 1, 1
-----------------------------------------

From :doc:`/api/gallery/adversarial/foundations/plot_19_least_squares_gan`.
The package uses the targets 0, 1 and 1, which do not satisfy the two
conditions for the Pearson divergence. Show that the integral
:math:`\int (p_d + p_g)(D^* - c)^2 dx` is then :math:`(\chi^2 + 2) / 4`, so it has the
same minimum, and check it for the shift :math:`\delta = 1`.

.. dropdown:: Solution

   .. doctest::

      >>> x = np.linspace(-12, 13, 20001)
      >>> dx = x[1] - x[0]
      >>> p, q = (np.exp(-((x - m) ** 2) / 2) / np.sqrt(2 * np.pi) for m in (0, 1))
      >>> integral = np.sum((p + q) * (p / (p + q) - 1) ** 2) * dx
      >>> chi2 = np.sum((p - q) ** 2 / (p + q)) * dx
      >>> bool(np.isclose(integral, (chi2 + 2) / 4, rtol=1e-6))
      True

   Here :math:`D^* = p_d / (p_d + p_g)`, so the integral is
   :math:`\int p_g^2 / (p_d + p_g)\, dx`. Write :math:`p_g = (s - d)/2` with
   :math:`s = p_d + p_g` and :math:`d = p_d - p_g`. Then
   :math:`p_g^2 / s = (s - 2d + d^2/s)/4`, and since :math:`\int s = 2`, :math:`\int d = 0`
   and :math:`\int d^2/s = \chi^2`, the integral is :math:`(2 + \chi^2)/4`. It is
   smallest, 1/2, exactly when the two densities agree.

5. InfoGAN: more code values than modes
---------------------------------------

From :doc:`/api/gallery/adversarial/foundations/plot_21_infogan`.
Give the code eight values instead of four. How much does the code then tell
about the mode, and how large does the bound get? Where does the extra
information go?

.. dropdown:: Solution

   .. doctest::

      >>> means = adv.mixture_means(4)
      >>> G, D = adv.mlp_generator(2 + 8, hidden=32, rng=0), adv.Critic([2, 32, 32, 1], rng=10)
      >>> Q = nn.MLP([2, 32, 8], "relu", rng=20)
      >>> run = adv.train_infogan(G, D, Q, adv.mixture_sampler(4, scale=0.2), 2, 8, steps=1500, seed=0)
      >>> mode = ((run.samples[:, None] - means) ** 2).sum(axis=-1).argmin(axis=1)
      >>> bool(np.isclose(adv.code_information(run.codes, mode), np.log(4), atol=0.05))
      True
      >>> bool(np.log(4) + 0.3 < run.information[-100:].mean() < np.log(8))
      True

   The mode has only four values, so the code cannot say more than
   :math:`\log 4 = 1.386` nats about it, and it says all of that. The bound climbs
   to about 2.0, close to :math:`\log 8 = 2.079`. Each mode is owned by two code
   values, and the generator makes them distinguishable by giving each its own
   part of the Gaussian. The reward asks for a code that can be read back. It
   does not know how many classes the data has.

6. Adversarial imitation: a world without slips
-----------------------------------------------

From :doc:`/api/gallery/adversarial/foundations/plot_28_gail`.
Remove the slipping (``slip=0``) and give both methods a single episode. Why
does cloning now do as well as the expert?

.. dropdown:: Solution

   .. doctest::

      >>> P, reward = adv.gridworld(8, slip=0.0), np.zeros((64, 4))
      >>> reward[-1] = 1.0
      >>> expert = adv.optimal_policy(reward, P)
      >>> best = (adv.occupancy(expert, P) * reward).sum()
      >>> seen = adv.demonstrations(expert, P, 1, seed=0)
      >>> int((seen.sum(axis=1) > 0).sum())
      15
      >>> for policy in (adv.behavior_cloning(seen), adv.train_gail(seen, P).policy):
      ...     print(f"{(adv.occupancy(policy, P) * reward).sum() / best:.3f}")
      1.000
      1.000

   The expert and the grid are both deterministic, so every episode follows the
   same 15 states. Cloning copies the right action in each of them and never
   leaves the path, so the 49 states it knows nothing about do not matter.
   Cloning fails when errors or noise lead to states that the demonstrations do
   not cover.


7. BiGAN: the direction of the latent
-------------------------------------

From :doc:`/api/gallery/adversarial/foundations/plot_22_bigan`.
The curve has an order, from left to right. Measure the rank correlation
between the first coordinate of :math:`x` and :math:`E(x)`. Why can its sign not be
predicted?

.. dropdown:: Solution

   .. doctest::

      >>> def sample_real(rng, n):
      ...     t = rng.uniform(-2, 2, size=(n, 1))
      ...     return np.hstack([t, np.sin(1.5 * t)]) + 0.05 * rng.normal(size=(n, 2))
      >>> G, E = nn.MLP([1, 64, 64, 2], "relu", rng=0), nn.MLP([2, 64, 64, 1], "relu", rng=10)
      >>> D = adv.Critic([3, 64, 64, 1], rng=20)
      >>> run = adv.train_bigan(G, E, D, sample_real, latent_dim=1, steps=2000, seed=0)
      >>> x = sample_real(np.random.default_rng(99), 1000)
      >>> with nn.no_grad():
      ...     z = E(nn.Tensor(x)).data.ravel()
      >>> rank = lambda v: np.argsort(np.argsort(v))
      >>> bool(abs(np.corrcoef(rank(x[:, 0]), rank(z))[0, 1]) > 0.99)
      True

   The encoder orders the points almost perfectly, but over four seeds the
   correlation was -1, 1, 1 and -1. The prior :math:`N(0, 1)` is symmetric:
   replacing :math:`G(z)` by :math:`G(-z)` and :math:`E(x)` by :math:`-E(x)` gives pairs
   with the same loss, so the initialization decides. In more dimensions every
   rotation of the latent space is such a symmetry, and single latent
   coordinates mean nothing by themselves.

8. WGAN: how clipping sets the Lipschitz constant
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

9. TTUR: the largest stable step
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

10. Spectral normalization: how fast power iteration converges
--------------------------------------------------------------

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

11. R1 and the Dirac-GAN: the best penalty
------------------------------------------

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

12. Extragradient: the best step size
-------------------------------------

From :doc:`/api/gallery/adversarial/dynamics/plot_24_optimistic_extragradient`.
Which step size makes extragradient fastest on the bilinear game, and how
much does each step then shrink the distance? Above which step does it
diverge?

.. dropdown:: Solution

   .. doctest::

      >>> for h in (0.3, np.sqrt(0.5), 0.9, 1.1):
      ...     d = adv.quadratic_game(
      ...         1.0, 1.0, steps=50, lr=h, a=0.0, b=1.0, c=0.0, method="extragradient"
      ...     ).distance
      ...     print(f"{h:.3f} {d[1] / d[0]:.4f} {np.sqrt(1 - h**2 + h**4):.4f}")
      0.300 0.9582 0.9582
      0.707 0.8660 0.8660
      0.900 0.9198 0.9198
      1.100 1.1199 1.1199

   The factor :math:`\sqrt{1 - h^2 + h^4}` is smallest at :math:`h^2 = 1/2`, where it
   is :math:`\sqrt{3}/2 \approx 0.866`. It reaches 1 at :math:`h = 1`, so larger steps
   diverge. Looking ahead cures the rotation only if the trial point is not too
   far away. For a coupling :math:`b` the same holds for :math:`hb`, and when the
   couplings differ the largest one limits the step.

13. Hinge loss: the optimal discriminator
-----------------------------------------

From :doc:`/api/gallery/adversarial/images/plot_23_projection_self_attention`.
The hinge loss can be minimized separately at each :math:`x`. Show that the best
:math:`D` is the sign of :math:`p_d - p_g` and that its loss is
:math:`2 (1 - \mathrm{TV}(p_d, p_g))`, with TV the total variation distance.
Check both on two Gaussians.

.. dropdown:: Solution

   .. doctest::

      >>> x = np.linspace(-10, 11, 4001)
      >>> dx = x[1] - x[0]
      >>> p, q = (np.exp(-((x - m) ** 2) / 2) / np.sqrt(2 * np.pi) for m in (0, 1))
      >>> t = np.linspace(-2, 2, 81)[:, None]
      >>> loss = p * np.maximum(0, 1 - t) + q * np.maximum(0, 1 + t)
      >>> differ = abs(p - q) > 1e-9
      >>> best = t[loss.argmin(axis=0), 0]
      >>> bool(np.allclose(best[differ], np.sign(p - q)[differ]))
      True
      >>> tv = np.sum(abs(p - q)) * dx / 2
      >>> bool(np.isclose(np.sum(loss.min(axis=0)) * dx, 2 * (1 - tv), rtol=1e-6))
      True

   For :math:`-1 \le t \le 1` the integrand is :math:`p_d (1 - t) + p_g (1 + t)`, a
   straight line in :math:`t` with slope :math:`p_g - p_d`; outside that interval it
   only grows. The minimum is therefore at :math:`t = 1` where :math:`p_d > p_g` and
   at :math:`t = -1` where :math:`p_d < p_g`, with value :math:`2 \min(p_d, p_g)`.
   Integrating gives :math:`2 (1 - \mathrm{TV})`. The optimal output says only which
   density is larger, not by how much, unlike the log ratio that the
   cross-entropy recovers.

14. Relativistic loss: two shifted Gaussians
--------------------------------------------

From :doc:`/api/gallery/adversarial/dynamics/plot_27_relativistic_gan`.
Let the real samples be :math:`N(\mu, 1)` and the generated ones
:math:`N(0, 1)`. What is the optimal critic, and what are the two losses at
that critic? Compare the generator loss with that of an ordinary minimax GAN
as :math:`\mu` grows.

.. dropdown:: Solution

   The optimal critic is the log-density ratio, :math:`C(x) = \mu x` up to a
   constant. The difference :math:`\Delta = C(x) - C(G(z))` is then
   :math:`N(\mu^2, 2\mu^2)`, and the losses are the means of
   :math:`\mathrm{softplus}(\mp\Delta)`, which a Gauss-Hermite rule evaluates:

   .. doctest::

      >>> t, w = np.polynomial.hermite_e.hermegauss(80)
      >>> w = w / w.sum()
      >>> for mu in (0, 1, 2, 4):
      ...     delta = mu**2 + np.sqrt(2) * mu * t
      ...     loss_d, loss_g = (w * np.logaddexp(0, [-delta, delta])).sum(axis=1)
      ...     minimax = -(w * np.logaddexp(0, mu * t - mu**2 / 2)).sum()
      ...     print(mu, f"{loss_d:.3f} {loss_g:.3f} {minimax:.3f}")
      0 0.693 0.693 -0.693
      1 0.492 1.492 -0.582
      2 0.193 4.193 -0.356
      4 0.007 16.007 -0.060

   Since :math:`\mathrm{softplus}(\Delta) - \mathrm{softplus}(-\Delta) = \Delta`, the
   losses differ by :math:`\mathbb{E}[\Delta] = \mu^2`, which is
   :math:`\mathrm{KL}(p \| q) + \mathrm{KL}(q \| p)`. The relativistic generator
   loss therefore keeps growing with the distance, while the minimax loss
   levels off at 0.


15. StyleGAN2: the path length of a linear generator
----------------------------------------------------

From :doc:`/api/gallery/adversarial/images/plot_25_stylegan2`.
For a linear generator :math:`g(w) = A w` the Jacobian is :math:`A`. Show that the
mean squared path length is :math:`\|A\|_F^2 / (HW)` (the images :math:`y` are
divided by :math:`\sqrt{HW}`), and check it with
:func:`~generativeaikit.adversarial.path_lengths`.

.. dropdown:: Solution

   .. doctest::

      >>> A = np.random.default_rng(0).normal(size=(64, 4))
      >>> synthesize = lambda w: (w @ nn.Tensor(A.T)).reshape(-1, 1, 8, 8)
      >>> w = np.random.default_rng(1).normal(size=(20000, 4))
      >>> lengths = adv.path_lengths(synthesize, w, rng=2)
      >>> print(f"{np.mean(lengths**2):.2f} {np.sum(A**2) / 64:.2f}")
      4.08 4.10

   With :math:`y = n / \sqrt{HW}` and :math:`n \sim N(0, I)`,

   .. math::

      \mathbb{E} \|A^\top y\|^2 = \mathrm{tr}(A^\top \mathbb{E}[y y^\top] A)
      = \frac{\mathrm{tr}(A^\top A)}{HW} = \frac{\|A\|_F^2}{HW}.

   The mean length thus measures the overall size of the Jacobian. Its spread is
   what the penalty reduces: here it comes only from :math:`y`, because a linear
   map has the same Jacobian at every :math:`w`, and it vanishes as the image grows
   if the columns of :math:`A` are orthogonal and equally long.

16. Augmentation: undoing random turns
--------------------------------------

From :doc:`/api/gallery/adversarial/images/plot_26_differentiable_augmentation`.
Images are upright 70% of the time and upside down 30%. Turn them at random
with :math:`p = 0.5` and recover the original frequencies from 20000 augmented
images. How much does the inversion amplify the sampling noise, and what
happens as :math:`p \to 1`?

.. dropdown:: Solution

   .. doctest::

      >>> rng, truth = np.random.default_rng(0), np.array([0.7, 0.0, 0.3, 0.0])
      >>> for p in (0.5, 0.9, 0.99):
      ...     M = adv.rotation_mixing(p)
      ...     seen = rng.multinomial(20000, M @ truth) / 20000
      ...     error = abs(np.linalg.solve(M, seen) - truth).max()
      ...     print(p, f"{1 / np.linalg.eigvalsh(M).min():.0f} {error:.3f}")
      0.5 2 0.009
      0.9 10 0.017
      0.99 100 0.525

   The eigenvalues of the matrix are 1 and three times :math:`1 - p`, so the
   inversion multiplies the noise by up to :math:`1/(1-p)`: 2, 10 and 100 here. At
   :math:`p = 0.5` the frequencies come back to within 0.01. At 0.99 the matrix is
   still invertible, but 20000 images are far too few. At :math:`p = 1` all four
   orientations are equally frequent whatever the original, and nothing can be
   recovered. This is why ``AdaptiveAugment`` caps :math:`p` at 0.85 by default.
