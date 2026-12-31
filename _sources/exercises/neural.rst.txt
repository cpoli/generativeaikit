Exercises: generativeaikit.neural
=================================

.. include:: /_generated/nav/neural.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build's doctests, so its code is known to work.

The solutions share this setup:

.. doctest::

   >>> nn = generativeaikit.neural
   >>> from generativeaikit.neural.systems import history

1. Threshold logic: a majority gate
-----------------------------------

From :doc:`/api/gallery/neural/foundations/plot_01_threshold_logic`. Build a
three-input majority gate, which fires when at least two inputs are on, from a
single McCulloch-Pitts unit.

.. dropdown:: Solution

   .. doctest::

      >>> X = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])
      >>> history.threshold_unit(X, weights=(1, 1, 1), threshold=2)
      array([0, 0, 0, 1, 0, 1, 1, 1])
      >>> bool((history.threshold_unit(X, (1, 1, 1), 2) == (X.sum(1) >= 2)).all())
      True

   Equal weights and a threshold of two count the active inputs. Majority is
   linearly separable, unlike XOR: the plane :math:`x_1 + x_2 + x_3 = 1.5`
   separates the four "yes" corners of the cube from the four "no" corners.

2. Perceptron: mistakes and the margin
--------------------------------------

From :doc:`/api/gallery/neural/foundations/plot_02_perceptron`. Place 200
points at distance :math:`\gamma` on either side of a tilted line and halve
:math:`\gamma` three times. How does the mistake count compare with
Novikoff's bound :math:`(R/\gamma)^2`?

.. dropdown:: Solution

   .. doctest::

      >>> u = np.array([np.cos(1.0), np.sin(1.0)])  # the separating direction
      >>> t = np.array([-u[1], u[0]])  # along the line
      >>> for gamma in (0.2, 0.1, 0.05, 0.025):
      ...     rng = np.random.default_rng(0)
      ...     s, y = rng.uniform(-1, 1, 200), rng.choice([-1, 1], 200)
      ...     x = s[:, None] * t + (y * gamma)[:, None] * u
      ...     runs = [history.perceptron(x, y, epochs=10_000, seed=k) for k in range(5)]
      ...     assert all(r.converged for r in runs)
      ...     mistakes = np.mean([r.total_mistakes for r in runs])
      ...     bound = history.novikoff_bound(x, y, u, 0.0)
      ...     print(f"gamma={gamma:<5}: {mistakes:5.1f} mistakes, bound {bound:6.0f}")
      gamma=0.2  :  11.6 mistakes, bound     51
      gamma=0.1  :  18.0 mistakes, bound    200
      gamma=0.05 :  30.0 mistakes, bound    797
      gamma=0.025:  64.4 mistakes, bound   3184

   The bound grows like :math:`1/\gamma^2`, four times per halving, and the
   perceptron always stays below it. On these random points the mistake count
   grows only about twofold per halving. The bound is a worst case over every
   order of presentation, and random orders rarely come close to it.

3. LMS: the largest stable step size
------------------------------------

From :doc:`/api/gallery/neural/foundations/plot_03_adaline_lms`. Train
ADALINE on a consistent linear target with step sizes that are multiples of
:math:`1 / \max_i \|x_i\|^2`. Where does it diverge?

.. dropdown:: Solution

   .. doctest::

      >>> x = np.random.default_rng(1).normal(size=(50, 3))
      >>> d = x @ np.array([1.0, -2.0, 0.5])
      >>> R2 = float((x**2).sum(1).max())
      >>> with np.errstate(all="ignore"):
      ...     for c in (1, 2, 4, 6, 8):
      ...         mse = history.lms(x, d, lr=c / R2, epochs=50, seed=0).mse[-1]
      ...         print(c, "converges" if mse < 1e-12 else "diverges")
      1 converges
      2 converges
      4 converges
      6 converges
      8 diverges

   Each LMS update multiplies the error on its own sample by
   :math:`1 - \eta \|x_i\|^2`, so :math:`\eta < 2 / \max_i \|x_i\|^2` keeps
   every single update contractive and is always safe. It is sufficient, not
   necessary: most samples are much shorter than the longest one, and the
   average over an epoch still contracts up to about six times that step
   here. The exact limit depends on the data, which is why the classical
   condition is the conservative one.

4. Forward mode: a dual cosine
------------------------------

From :doc:`/api/gallery/neural/foundations/plot_04_forward_mode`. Add a
``dual_cos`` and differentiate :math:`\cos(x^2)` at :math:`x = 1.3`.

.. dropdown:: Solution

   .. doctest::

      >>> def dual_cos(z):
      ...     return history.Dual(np.cos(z.value), -np.sin(z.value) * z.tangent)
      >>> value, slope = history.jvp(lambda z: dual_cos(z * z), 1.3, 1.0)
      >>> round(float(value), 6), round(float(slope), 6)
      (-0.118922, -2.581549)
      >>> round(float(-np.sin(1.3**2) * 2 * 1.3), 6)
      -2.581549

   The new primitive only needs :math:`\cos' = -\sin` times the incoming
   tangent. The product rule in ``Dual.__mul__`` supplies the inner
   derivative :math:`2x`, so the chain rule assembles itself.

5. Vanishing gradients: an orthogonal linear stack
--------------------------------------------------

From :doc:`/api/gallery/neural/deep/plot_10_vanishing_gradients`. Set the
weights of a 20-layer linear stack to :math:`\gamma` times random orthogonal
matrices. For which :math:`\gamma` does the gradient neither vanish nor
explode?

.. dropdown:: Solution

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> for gamma in (0.9, 1.0, 1.1):
      ...     g = np.ones(32)
      ...     for _ in range(20):
      ...         g = history.orthogonal((32, 32), rng, gain=gamma).T @ g
      ...     print(gamma, round(float(np.linalg.norm(g) / np.sqrt(32)), 3))
      0.9 0.122
      1.0 1.0
      1.1 6.727

   An orthogonal matrix preserves every norm, so the backward product scales
   the gradient by exactly :math:`\gamma^{20}`: :math:`0.9^{20} = 0.12` and
   :math:`1.1^{20} = 6.73`. Only :math:`\gamma = 1` is stable. Gaussian
   weights preserve the norm only on average, and nonlinearities shrink it
   further, which is what the variance-preserving initializations correct.

6. Glorot initialization: the uniform bound
-------------------------------------------

From :doc:`/api/gallery/neural/deep/plot_11_xavier_init`. Derive the variance
of :math:`U[-a, a]` and check the :math:`\sqrt{6 / (n_\text{in} +
n_\text{out})}` bound.

.. dropdown:: Solution

   For :math:`w \sim U[-a, a]`, :math:`\operatorname{Var}(w) = \frac{1}{2a}
   \int_{-a}^{a} w^2\, dw = a^2 / 3`. Setting this to :math:`2 / (n_\text{in}
   + n_\text{out})` gives :math:`a = \sqrt{6 / (n_\text{in} + n_\text{out})}`.

   .. doctest::

      >>> W = nn.xavier_uniform((200, 300), rng=np.random.default_rng(0))
      >>> a = np.sqrt(6 / 500)
      >>> bool(np.abs(W).max() <= a), round(float(W.var() * 500 / 2), 2)
      (True, 1.0)

7. Dropout: the mean is unchanged
---------------------------------

From :doc:`/api/gallery/neural/deep/plot_13_dropout`. Check numerically that
the dropout mask leaves the mean activation unchanged in training mode.

.. dropdown:: Solution

   .. doctest::

      >>> drop = nn.Dropout(0.5, rng=0)
      >>> out = drop(nn.Tensor(np.ones((1000, 100)))).data
      >>> round(float((out == 0).mean()), 2), round(float(out.mean()), 2)
      (0.5, 1.0)
      >>> sorted(np.unique(out).tolist())
      [0.0, 2.0]

   Half the units are zeroed and the survivors are doubled, so
   :math:`\mathbb{E}[\tilde h] = (1 - p) \cdot h / (1 - p) = h`. Because the
   rescaling happens during training ("inverted" dropout), evaluation mode
   is the identity and needs no correction.

8. Adam: without bias correction
--------------------------------

From :doc:`/api/gallery/neural/deep/plot_14_adam`. Remove the bias
correction. How large is the first step, with :math:`\beta_1 = 0.9` and
:math:`\beta_2 = 0.999`?

.. dropdown:: Solution

   .. doctest::

      >>> b1, b2, lr = 0.9, 0.999, 1e-3
      >>> g = np.array([1e-3, 1.0, 1e3])  # gradients of very different scales
      >>> raw = lr * (1 - b1) * g / (np.sqrt((1 - b2) * g**2) + 1e-8)
      >>> np.round(raw / lr, 3)
      array([3.161, 3.162, 3.162])
      >>> p = nn.Tensor(np.zeros(3), requires_grad=True)
      >>> opt = nn.Adam([p], lr=lr)
      >>> (p * nn.Tensor(g)).sum().backward()
      >>> opt.step()
      >>> np.round(-p.data / lr, 3)
      array([1., 1., 1.])

   Both averages start at zero, so after one step :math:`m_1 = (1 -
   \beta_1) g` and :math:`v_1 = (1 - \beta_2) g^2`. Without correction the
   step is :math:`\eta (1 - \beta_1) / \sqrt{1 - \beta_2} = 0.1 / 0.0316
   \approx 3.16\,\eta` for every parameter, whatever the gradient's scale.
   Dividing by :math:`1 - \beta_1^t` and :math:`1 - \beta_2^t` makes it
   exactly :math:`\eta`. With :math:`\beta_2` closer to 1 the uncorrected
   early steps grow larger still.

9. Normalization: what each one ignores
---------------------------------------

From :doc:`/api/gallery/neural/deep/plot_17_layer_norm`. Show that layer norm
is invariant to rescaling one sample, :math:`z \mapsto c z`, and batch norm to
rescaling one feature.

.. dropdown:: Solution

   .. doctest::

      >>> z = np.random.default_rng(0).normal(size=(8, 16))
      >>> by_sample, by_feature = z.copy(), z.copy()
      >>> by_sample[3] *= 5
      >>> by_feature[:, 2] *= 5
      >>> ln = nn.LayerNorm(16)
      >>> def change(f, a):
      ...     return float(np.abs(f(nn.Tensor(a)).data - f(nn.Tensor(z)).data).max())
      >>> change(ln, by_sample) < 1e-4, change(history.batch_norm, by_feature) < 1e-4
      (True, True)
      >>> change(ln, by_feature) > 0.1, change(history.batch_norm, by_sample) > 0.1
      (True, True)

   Layer norm divides each row by its own standard deviation, so scaling a
   row by :math:`c` cancels; batch norm does the same for each column. The
   remaining difference, about :math:`10^{-5}`, comes from :math:`\epsilon`
   in the denominator. Scaling along the other axis changes the statistics
   of every entry it touches, so neither method ignores it.

10. Gradient checkpointing: recursive segments
----------------------------------------------

From :doc:`/api/gallery/neural/deep/plot_18_checkpointing`. Checkpoint the
segments recursively. How does the memory grow with :math:`n` then?

.. dropdown:: Solution

   With :math:`r` nested levels of :math:`n^{1/r}` segments each, the
   backward pass holds the checkpoints of one segment per level, about
   :math:`r\, n^{1/r}` activations, and recomputes each layer up to
   :math:`r` times. One level is the :math:`2\sqrt{n}` of the example.

   .. doctest::

      >>> def memory(n, r):
      ...     return r * n ** (1 / r)
      >>> for n in (64, 4096, 2**20):
      ...     r = min(range(1, 40), key=lambda r: memory(n, r))
      ...     print(n, round(2 * np.sqrt(n)), r, round(memory(n, r), 1))
      64 16 4 11.3
      4096 128 8 22.6
      1048576 2048 14 37.7

   The best depth is :math:`r \approx \ln n`, where :math:`r\, n^{1/r} = e
   \ln n`: memory grows logarithmically, for :math:`O(n \log n)` compute.
   Binary recursion (Griewank's ``revolve`` uses an optimal schedule) gives
   the same :math:`O(\log n)` order.

11. Weight decay: SGD makes no distinction
------------------------------------------

From :doc:`/api/gallery/neural/deep/plot_19_adamw`. Show that for plain SGD,
L2 regularization with :math:`\lambda` and decoupled decay with
:math:`\lambda` give identical trajectories.

.. dropdown:: Solution

   .. doctest::

      >>> def run(decoupled, lr=0.1, wd=0.5):
      ...     p = nn.Tensor(np.array([1.0, -2.0]), requires_grad=True)
      ...     opt = nn.SGD([p], lr=lr, weight_decay=0.0 if decoupled else wd)
      ...     path = []
      ...     for _ in range(20):
      ...         opt.zero_grad()
      ...         ((p - 3.0) ** 2).sum().backward()
      ...         if decoupled:
      ...             p.data -= lr * wd * p.data  # shrink, then take the loss step
      ...         opt.step()
      ...         path.append(p.data.copy())
      ...     return np.array(path)
      >>> bool(np.allclose(run(decoupled=False), run(decoupled=True), atol=1e-12))
      True

   With L2 the step is :math:`\theta - \eta(g + \lambda\theta)`, and decoupled
   decay is :math:`(\theta - \eta\lambda\theta) - \eta g`: the same numbers.
   Only an optimizer that rescales the gradient, as Adam does, separates the
   two, because it rescales :math:`\lambda\theta` as well.

12. Stochastic gradient descent: steps 1/t
------------------------------------------

From
:doc:`/api/gallery/neural/foundations/plot_20_stochastic_gradient_descent`.
Which estimator do the steps :math:`a_t = 1/t` compute when the measurement is
:math:`g_t = \theta_t - x_t`, with :math:`x_t` a noisy sample?

.. dropdown:: Solution

   .. doctest::

      >>> x = np.random.default_rng(0).normal(loc=2.0, size=500)
      >>> theta = 10.0
      >>> for t, sample in enumerate(x, start=1):
      ...     theta -= (theta - sample) / t
      >>> bool(np.isclose(theta, x.mean(), rtol=1e-6))
      True

   The sample mean: :math:`\theta_t = \frac{t-1}{t}\theta_{t-1} + \frac{1}{t}x_t`. The
   first step, of size 1, erases the starting point. The mean squared error of a mean of
   :math:`t` samples with unit variance is :math:`1/t`, the line in the example's figure.

13. Momentum: a constant slope
------------------------------

From :doc:`/api/gallery/neural/foundations/plot_21_momentum`. How far does
momentum :math:`\mu` carry each step along a constant slope, compared with
plain gradient descent?

.. dropdown:: Solution

   .. doctest::

      >>> def last_step(momentum, steps=200):
      ...     p = nn.Tensor(np.zeros(1), requires_grad=True)
      ...     opt = nn.SGD([p], lr=0.1, momentum=momentum)
      ...     for _ in range(steps):
      ...         before = p.data.copy()
      ...         p.grad = np.ones(1)
      ...         opt.step()
      ...     return float((before - p.data)[0])
      >>> for mu in (0.5, 0.9):
      ...     print(mu, round(last_step(mu) / last_step(0.0), 3))
      0.5 2.0
      0.9 10.0

   The velocity converges to :math:`g(1 + \mu + \mu^2 + \dots) = g/(1-\mu)`, so
   :math:`\mu = 0.9` multiplies the step by 10. This is why a learning rate tuned without
   momentum is too large with it.

14. He initialization: the leaky rectifier
------------------------------------------

From :doc:`/api/gallery/neural/deep/plot_22_he_initialization`. A leaky
rectifier multiplies negative inputs by :math:`a` instead of 0. Which gain
:math:`g`, with :math:`\operatorname{Var}(W) = g^2/n_\text{in}`, keeps the
size of the signal?

.. dropdown:: Solution

   .. doctest::

      >>> z = np.random.default_rng(0).normal(size=1_000_000)
      >>> for a in (0.0, 0.2, 1.0):
      ...     kept = np.mean(np.where(z > 0, z, a * z) ** 2)
      ...     gain = np.sqrt(2 / (1 + a**2))
      ...     print(a, round(float(gain), 3), bool(np.isclose(gain**2 * kept, 1, rtol=1e-6, atol=0.01)))
      0.0 1.414 True
      0.2 1.387 True
      1.0 1.0 True

   Half of the mean square passes unchanged and the other half is multiplied by
   :math:`a^2`, so a fraction :math:`(1 + a^2)/2` is left and :math:`g = \sqrt{2/(1 + a^2)}`.
   It is He's :math:`\sqrt 2` for a rectifier and 1 for a linear unit.

15. AdaGrad and RMSProp: the distance travelled
-----------------------------------------------

From :doc:`/api/gallery/neural/deep/plot_23_adagrad_rmsprop`. Under a constant
gradient, how far does AdaGrad travel in :math:`t` steps, and how far does
RMSProp?

.. dropdown:: Solution

   .. doctest::

      >>> def travel(method, steps):
      ...     p = nn.Tensor(np.zeros(1), requires_grad=True)
      ...     opt = method([p], lr=0.1)
      ...     for _ in range(steps):
      ...         p.grad = np.ones(1)
      ...         opt.step()
      ...     return float(-p.data[0])
      >>> for steps in (100, 10_000):
      ...     print(steps, round(travel(history.AdaGrad, steps), 2), round(travel(history.RMSProp, steps), 1))
      100 1.86 10.9
      10000 19.85 1000.9

   AdaGrad's steps add up to :math:`\eta\sum 1/\sqrt{t} \approx 2\eta\sqrt{t}`, and
   RMSProp's to about :math:`\eta t`. Both can reach any point, but AdaGrad needs four times
   as many steps to go twice as far.

16. Gradient clipping: the direction of the step
------------------------------------------------

From :doc:`/api/gallery/neural/deep/plot_24_gradient_clipping`. Does clipping
the norm change the direction of the step? Compare it with clipping each
component to :math:`[-c, c]`.

.. dropdown:: Solution

   .. doctest::

      >>> p = nn.Tensor(np.zeros(2), requires_grad=True)
      >>> g = np.array([30.0, 0.4])
      >>> p.grad = g.copy()
      >>> norm = nn.clip_grad_norm([p], 1.0)
      >>> def cosine(u, v):
      ...     return u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
      >>> bool(np.isclose(cosine(p.grad, g), 1, rtol=1e-6))
      True
      >>> round(float(cosine(np.clip(g, -1, 1), g)), 2)
      0.93

   Clipping the norm multiplies the whole gradient by one number, so the step is still a
   descent direction, only shorter. Clipping each component turns it towards the small
   components.

17. Random labels: counting labellings
--------------------------------------

From :doc:`/api/gallery/neural/deep/plot_25_random_labels`. How many
labellings of :math:`n` samples in 10 classes must a network be able to
produce if it can memorize any of them? How many bits is that per sample?

.. dropdown:: Solution

   .. doctest::

      >>> n = 300
      >>> len(str(10**n)) - 1  # the power of ten
      300
      >>> round(float(np.log2(10)), 2)  # bits per sample
      3.32

   All :math:`10^n` of them, or :math:`n \log_2 10` bits: about 1000 bits for the 300
   digits of the example, stored in 19210 parameters. A bound that depends only on the
   number of functions the network can represent is then empty, because it must also hold
   for the random labels, where the test accuracy is at chance.

18. The neural tangent kernel: what is learned first
----------------------------------------------------

From :doc:`/api/gallery/neural/deep/plot_26_neural_tangent_kernel`. Which part
of the error does training with a constant kernel remove first?

.. dropdown:: Solution

   .. doctest::

      >>> x = np.random.default_rng(0).normal(size=(20, 10))
      >>> x /= np.linalg.norm(x, axis=1, keepdims=True)
      >>> eigenvalues, modes = np.linalg.eigh(history.relu_ntk(x, x))
      >>> start = residual = modes.sum(axis=1)  # the same amount of each mode
      >>> K, lr = history.relu_ntk(x, x), 1 / eigenvalues[-1]
      >>> for _ in range(10):
      ...     residual = residual - lr * K @ residual
      >>> left = modes.T @ residual
      >>> bool(np.allclose(left, (1 - lr * eigenvalues) ** 10, rtol=1e-6, atol=1e-12))
      True
      >>> bool(np.all(np.diff(left) <= 1e-12))  # less is left of the larger eigenvalues
      True

   The components along the eigenvectors with the largest eigenvalues: each one shrinks by
   its own factor :math:`1 - \eta\lambda` per step. For the usual kernels these are the
   smooth functions, so a wide network fits the broad trend before the details, and
   stopping early leaves the details out.
