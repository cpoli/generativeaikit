Normalizing flows: breakthroughs
================================

.. include:: /_generated/nav/flows.rst

.. epigraph::

   "The flow can be viewed as a sequence of invertible transformations that maps the
   initial density into a valid probability distribution."
   -- Danilo Rezende and Shakir Mohamed, *Variational inference with normalizing
   flows*, 2015

A normalizing flow writes a density as the image of a simple one under an invertible map
:math:`x = f^{-1}(z)`, and the change-of-variables formula
:math:`\log p(x) = \log \phi(f(x)) + \log|\det \partial f / \partial x|` gives an exact
likelihood. The whole field is a search for maps that are expressive and still cheap to
invert and to differentiate. The first answer was iterative: Chen and Gopinath (2000)
alternated rotations with one-dimensional Gaussianizations. Deep learning brought
*structured Jacobians*: coupling layers (NICE, RealNVP, Glow, spline flows) whose
Jacobians are triangular, autoregressive layers (MADE, MAF, IAF) that trade a fast
direction for a slow one, and planar layers built for variational inference. Neural
autoregressive flows showed that such layers can approximate any density. Then
*continuous time*: a neural ODE has a log-determinant that is the integral of a trace,
FFJORD estimated that trace with random probes, and invertible ResNets got the same
freedom from a contraction, with a likelihood that Residual Flows made unbiased. By 2020 the
limits were being mapped too: what an ODE cannot represent, what a density means for integer
data, and why a high likelihood does not mean a familiar input. Flows also moved to tori,
spheres and systems of particles, with the symmetry built in. Since 2022 the field has been about *regression instead of
likelihood*: flow matching, rectified flow, stochastic interpolants and minibatch optimal
transport train the ODE's velocity field directly, and the choice of training times
became a design decision of text-to-image models.

This chronology traces the ideas behind :mod:`generativeaikit.flows`. Nearly everything runs
in 2D, on standardized moons, rings and mixtures from :mod:`generativeaikit.datasets`, so a
flow's log-determinant can be compared with a brute-force Jacobian and a learned density
integrated on a grid to check that it sums to one. The exceptions are small images of 64
pixels, a sphere, and four particles in the plane. Continuous flows use fixed-step RK4
with direct backpropagation through the solver, not the adjoint method. The Boltzmann
generator entry uses a 2D double-well energy; the statistical mechanics behind it
(Boltzmann weights and free energies) belongs to
`physicskit <https://cpoli.github.io/physicskit/history/statphys_breakthroughs.html>`__.
Tabak and Vanden-Eijnden's 2010 density estimation by dual ascent is the field's
direct ancestor but is left out: its ascent on the log-likelihood functional has no
faithful small implementation separate from the iterative Gaussianization below.

.. contents:: Timeline
   :local:
   :depth: 1

2000 -- Iterative Gaussianization
---------------------------------

Scott Chen and Ramesh Gopinath noticed that rotating a density and Gaussianizing each
coordinate separately never increases its distance from a standard normal, and usually
decreases it. Each layer applies a rotation :math:`R` and a marginal map built from a
kernel density estimate of each coordinate's CDF,

.. math::

   z_j = \Phi^{-1}\!\big(F_j\big((R\,x)_j\big)\big), \qquad
   \log p(x) = \log \phi(z) + \sum_j \big[\log f_j(y_j) - \log \phi(z_j)\big],

so the log-density is exact and the fit needs no gradients at all.

*Implementation:* :func:`generativeaikit.flows.systems.gaussianization.fit_gaussianization`
stacks :class:`~generativeaikit.flows.systems.gaussianization.MarginalGaussianization` layers
with random rotations and tracks
:func:`~generativeaikit.flows.systems.gaussianization.gaussianity` per layer. Without rotations
the layers only repeat the first marginal map, and the example shows the NLL stuck well
above the rotated fit.

*References:* S. S. Chen and R. A. Gopinath, "Gaussianization", *Advances in Neural
Information Processing Systems 13* (2000), 423–429.

.. minigallery:: ../../examples/flows/foundations/plot_01_gaussianization.py

2014 -- NICE
------------

Laurent Dinh, David Krueger and Yoshua Bengio split the input in two halves and shifted
one by a neural function of the other,

.. math::

   y_1 = x_1, \qquad y_2 = x_2 + m(x_1), \qquad
   \det \frac{\partial y}{\partial x} = 1,

so the layer is inverted by subtraction and has a unit Jacobian whatever :math:`m` is. A
final diagonal scaling supplies the only volume change.

*Implementation:* :class:`generativeaikit.flows.systems.coupling.AdditiveCoupling` with
:class:`~generativeaikit.flows.systems.coupling.Scaling`, stacked by
:func:`~generativeaikit.flows.systems.coupling.coupling_stack`; the example checks the
log-determinant against :func:`~generativeaikit.flows.utils.brute_force_log_det`.

*References:* L. Dinh, D. Krueger and Y. Bengio, "NICE: Non-linear independent
components estimation", ICLR workshop (2015).
`arXiv:1410.8516 <https://arxiv.org/abs/1410.8516>`__.

.. minigallery:: ../../examples/flows/foundations/plot_02_nice.py

2015 -- Variational inference with planar flows
-----------------------------------------------

Danilo Rezende and Shakir Mohamed used a flow to make a variational posterior richer
than a Gaussian, training it by reverse KL against an unnormalized target. A planar layer
bends space along one direction,

.. math::

   f(z) = z + u\, h(w^\top z + b), \qquad
   \log\Big|\det \frac{\partial f}{\partial z}\Big| = \log\big|1 + u^\top h'(w^\top z + b)\, w\big|,

with :math:`u` constrained so that :math:`w^\top u \ge -1` keeps it invertible.

*Implementation:* :class:`generativeaikit.flows.systems.planar.PlanarFlow` with
:func:`~generativeaikit.flows.systems.training.fit_reverse_kl` on the ring energy
:func:`~generativeaikit.flows.systems.energies.ring_energy`; the KL falls with the number of
layers, and the exact log-partition comes from
:func:`~generativeaikit.flows.utils.grid_log_partition`.

*References:* D. J. Rezende and S. Mohamed, "Variational inference with normalizing
flows", *ICML* (2015), PMLR 37, 1530–1538.
`arXiv:1505.05770 <https://arxiv.org/abs/1505.05770>`__.

.. minigallery:: ../../examples/flows/variational/plot_04_planar_flows.py

2015 -- MADE
------------

Mathieu Germain, Karol Gregor, Iain Murray and Hugo Larochelle turned an autoencoder
into an autoregressive model by masking its weights: each unit gets a degree
:math:`m(k)`, and a connection survives only if

.. math::

   M^{(l)}_{k k'} = \mathbf 1\big[m^{(l)}(k) \ge m^{(l-1)}(k')\big], \qquad
   p(x) = \prod_i p(x_i \mid x_{<i}),

so one forward pass gives every conditional and the product is a normalized density.

*Implementation:* :class:`generativeaikit.flows.systems.autoregressive.MADE` built from
:func:`~generativeaikit.flows.systems.autoregressive.made_masks`, trained on 2D points
discretized to binary codes by :func:`~generativeaikit.flows.utils.binary_codes`. The example
checks that every input-to-output path respects the ordering and that the model's
probabilities sum to one.

*References:* M. Germain, K. Gregor, I. Murray and H. Larochelle, "MADE: Masked
autoencoder for distribution estimation", *ICML* (2015), PMLR 37, 881–889.
`arXiv:1502.03509 <https://arxiv.org/abs/1502.03509>`__.

.. minigallery:: ../../examples/flows/autoregressive/plot_03_made.py

2016 -- Inverse autoregressive flow
-----------------------------------

Diederik Kingma and colleagues inverted the direction of an autoregressive transform so
that *sampling* is parallel,

.. math::

   x_i = \mu_i(z_{<i}) + \sigma_i(z_{<i})\, z_i, \qquad
   \log\Big|\det \frac{\partial x}{\partial z}\Big| = \sum_i \log \sigma_i,

which is what a variational posterior needs: samples and their own densities in one pass.
Density evaluation of an arbitrary point becomes sequential.

*Implementation:* :class:`generativeaikit.flows.systems.autoregressive.IAF`, interleaved with
:class:`~generativeaikit.flows.systems.coupling.Permute` and trained by reverse KL on the ring
energy; importance weights recover the log-partition.

*References:* D. P. Kingma, T. Salimans, R. Jozefowicz, X. Chen, I. Sutskever and
M. Welling, "Improved variational inference with inverse autoregressive flow", *NeurIPS*
(2016). `arXiv:1606.04934 <https://arxiv.org/abs/1606.04934>`__.

.. minigallery:: ../../examples/flows/autoregressive/plot_06_iaf.py

2016 -- RealNVP
---------------

Laurent Dinh, Jascha Sohl-Dickstein and Samy Bengio gave the coupling layer a scale,

.. math::

   y_2 = x_2 \odot e^{s(x_1)} + t(x_1), \qquad
   \log\Big|\det \frac{\partial y}{\partial x}\Big| = \sum_j s_j(x_1),

keeping the inverse and the log-determinant as cheap as NICE's while letting every layer
change volume.

*Implementation:* :class:`generativeaikit.flows.systems.coupling.AffineCoupling`; the example
checks the log-determinant against the brute-force Jacobian to :math:`10^{-6}` and the
learned density's grid integral to 0.01.

*References:* L. Dinh, J. Sohl-Dickstein and S. Bengio, "Density estimation using Real
NVP", *ICLR* (2017). `arXiv:1605.08803 <https://arxiv.org/abs/1605.08803>`__.

.. minigallery:: ../../examples/flows/foundations/plot_05_realnvp.py

2017 -- Masked autoregressive flow
----------------------------------

George Papamakarios, Theo Pavlakou and Iain Murray stacked MADEs as Gaussian
autoregressive layers in the density direction,

.. math::

   z_i = \frac{x_i - \mu_i(x_{<i})}{\sigma_i(x_{<i})}, \qquad
   \log p(x) = \log\phi(z) - \sum_i \log\sigma_i(x_{<i}),

so likelihood is one parallel pass and sampling is sequential: the mirror image of IAF.

*Implementation:* :class:`generativeaikit.flows.systems.autoregressive.MAF`; the example checks
that the Jacobian is triangular with
:func:`~generativeaikit.flows.utils.brute_force_jacobian` and that the learned density
integrates to one.

*References:* G. Papamakarios, T. Pavlakou and I. Murray, "Masked autoregressive flow for
density estimation", *NeurIPS* (2017).
`arXiv:1705.07057 <https://arxiv.org/abs/1705.07057>`__.

.. minigallery:: ../../examples/flows/autoregressive/plot_07_maf.py

2018 -- Neural autoregressive flows
-----------------------------------

Chin-Wei Huang, David Krueger, Alexandre Lacoste and Aaron Courville replaced the affine map
of an autoregressive flow, which makes every conditional of one layer a Gaussian, by a small
network that is increasing by construction,

.. math::

   z_i = \operatorname{logit} \sum_j w_j\, \sigma(a_j x_i + b_j), \qquad
   a_j > 0, \quad w_j > 0, \quad \sum_j w_j = 1,

with :math:`a, b, w` computed from :math:`x_{<i}`. Sums of sigmoids approximate any increasing
function, and from this they proved that such flows can approximate any continuous density.

*Implementation:* :class:`generativeaikit.flows.systems.naf.NAF`, built on
:func:`~generativeaikit.flows.systems.naf.sigmoidal_flow` and inverted by bisection. On a
one-dimensional target with four modes the KL divergence falls from 0.75 nats with one unit,
where the map is affine, to 0.05 with four. On a ring of eight Gaussians one neural layer
reaches 0.14 nats, against 1.13 for three affine layers.

*References:* C.-W. Huang, D. Krueger, A. Lacoste and A. Courville, "Neural autoregressive
flows", *ICML* (2018), PMLR 80, 2078–2087.
`arXiv:1804.00779 <https://arxiv.org/abs/1804.00779>`__.

.. minigallery:: ../../examples/flows/autoregressive/plot_19_naf.py

2018 -- Glow
------------

Diederik Kingma and Prafulla Dhariwal replaced fixed permutations with a learned
invertible linear map, parameterized by an LU factorization so its log-determinant is a
sum of diagonal entries,

.. math::

   W = P L (U + \operatorname{diag} s), \qquad \log|\det W| = \sum_j \log|s_j|,

and added *actnorm*, a per-channel affine layer initialized from the first batch.

*Implementation:* :class:`generativeaikit.flows.systems.glow.ActNorm`,
:class:`~generativeaikit.flows.systems.glow.InvertibleLinear` and
:func:`~generativeaikit.flows.systems.glow.lu_decompose`, assembled by
:func:`~generativeaikit.flows.systems.glow.glow_stack`. In 2D the "1x1 convolution" is a
:math:`2 \times 2` matrix; the example checks its log-determinant and inverse.

*References:* D. P. Kingma and P. Dhariwal, "Glow: Generative flow with invertible 1x1
convolutions", *NeurIPS* (2018). `arXiv:1807.03039 <https://arxiv.org/abs/1807.03039>`__.

.. minigallery:: ../../examples/flows/foundations/plot_08_glow.py

2018 -- Neural ordinary differential equations
----------------------------------------------

Ricky Chen, Yulia Rubanova, Jesse Bettencourt and David Duvenaud treated a residual
network as the Euler discretization of an ODE and asked what happens in the limit. For a
flow, the log-density then obeys the *instantaneous change of variables*,

.. math::

   \frac{dz}{dt} = v(z, t), \qquad
   \frac{d \log p(z(t))}{dt} = -\operatorname{tr}\frac{\partial v}{\partial z},

so the log-determinant is an integral of a trace, and any field :math:`v` gives an
invertible map. The paper trained through the solver with the adjoint method.

*Implementation:* :class:`generativeaikit.flows.systems.continuous.CNF` with ``trace="exact"``,
integrated by :func:`~generativeaikit.flows.systems.continuous.rk4`. generativeaikit backpropagates
directly through the fixed RK4 steps instead of solving the adjoint ODE, which is exact
for the discretized map. The example shows the log-determinant and round-trip errors
falling as the step count grows (to :math:`5 \times 10^{-6}` and :math:`2 \times 10^{-7}`
at 32 steps).

*References:* R. T. Q. Chen, Y. Rubanova, J. Bettencourt and D. Duvenaud, "Neural
ordinary differential equations", *NeurIPS* (2018).
`arXiv:1806.07366 <https://arxiv.org/abs/1806.07366>`__.

.. minigallery:: ../../examples/flows/continuous/plot_09_neural_ode.py

2018 -- FFJORD
--------------

Will Grathwohl, Ricky Chen, Jesse Bettencourt, Ilya Sutskever and David Duvenaud removed
the cost of the exact trace, which takes :math:`d` backward passes, with Hutchinson's
unbiased estimator,

.. math::

   \operatorname{tr} A = \mathbb E_\varepsilon\big[\varepsilon^\top A\, \varepsilon\big],
   \qquad \mathbb E[\varepsilon \varepsilon^\top] = I,

using one vector-Jacobian product per probe. Rademacher probes have lower variance than
Gaussian ones because :math:`\varepsilon_j^2 = 1` removes the diagonal's contribution.

*Implementation:* :func:`generativeaikit.flows.systems.continuous.hutchinson_trace` with
:func:`~generativeaikit.flows.systems.continuous.rademacher` probes, used by ``CNF`` with
``trace="hutchinson"``. Unbiasedness is checked exactly by averaging over all
:math:`2^d` sign vectors; the example also compares Rademacher and Gaussian variances
(standard deviation 0.45 against 1.53).

*References:* W. Grathwohl, R. T. Q. Chen, J. Bettencourt, I. Sutskever and
D. Duvenaud, "FFJORD: Free-form continuous dynamics for scalable reversible generative
models", *ICLR* (2019). `arXiv:1810.01367 <https://arxiv.org/abs/1810.01367>`__.

.. minigallery:: ../../examples/flows/continuous/plot_10_ffjord.py

2019 -- Likelihood is not typicality
------------------------------------

An exact likelihood looks like a ready-made test for unfamiliar inputs. Eric Nalisnick, Akihiro
Matsukawa, Yee Whye Teh, Dilan Gorur and Balaji Lakshminarayanan showed that it is not: flows
trained on CIFAR-10 photographs gave higher likelihood to the house numbers of SVHN. The other
images are simpler, and for a Gaussian model :math:`p` and data :math:`q` with the same mean,

.. math::

   \mathbb{E}_q[\log p] - \mathbb{E}_p[\log p]
   = \tfrac12 \operatorname{tr}\!\big[\Sigma_p^{-1}(\Sigma_p - \Sigma_q)\big],

which is positive whenever :math:`q` is narrower. Such points lie near the mode, where the
density is highest but almost no sample falls. The same group then proposed to test
*typicality*: whether the mean log-likelihood of a batch is close to that of the training data.

*Implementation:* :func:`generativeaikit.flows.systems.typicality.gaussian_likelihood_gap` and
:func:`~generativeaikit.flows.systems.typicality.typicality_scores`. The datasets are small
simulated images: a coupling flow trained on noisy digits gives shapes of lower contrast and
noise 12 nats more than held-out digits. Flagging low likelihoods then finds the shapes with an
AUROC of 0.20, worse than guessing; the typicality test reaches 0.76 on single images and 0.99
on batches of ten. With equal noise in both sets the reversal goes away.

*References:* E. Nalisnick, A. Matsukawa, Y. W. Teh, D. Gorur and B. Lakshminarayanan, "Do deep
generative models know what they don't know?", *ICLR* (2019).
`arXiv:1810.09136 <https://arxiv.org/abs/1810.09136>`__. E. Nalisnick, A. Matsukawa, Y. W. Teh
and B. Lakshminarayanan, "Detecting out-of-distribution inputs to deep generative models using
typicality" (2019). `arXiv:1906.02994 <https://arxiv.org/abs/1906.02994>`__.

.. minigallery:: ../../examples/flows/foundations/plot_20_ood_likelihood.py

2019 -- Dequantization and Flow++
---------------------------------

Pixels are integers, and a density fitted to integers can put an ever narrower spike on each
value, so its likelihood has no upper limit. Uniform noise on the data was the usual remedy
(Uria, Murray and Larochelle, 2013), and Theis, van den Oord and Bethge (2015) showed that it
bounds the likelihood of a discrete model :math:`P(x) = \int_{[0,1)^d} p(x + u)\, du`. Jonathan
Ho, Xi Chen, Aravind Srinivas, Yan Duan and Pieter Abbeel learned the noise in Flow++,

.. math::

   \log P(x) \ge \mathbb{E}_{u \sim q(u \mid x)}
   \big[\log p(x + u) - \log q(u \mid x)\big],

so the flow no longer has to fill every unit cell evenly.

*Implementation:* :class:`generativeaikit.flows.systems.dequantization.VariationalDequantizer`
with :func:`~generativeaikit.flows.systems.dequantization.fit_dequantized`; the noise is a
logistic-normal network rather than the paper's flow. In two dimensions
:func:`~generativeaikit.flows.systems.dequantization.discrete_log_prob` computes the exact
:math:`\log P(x)`. For a fixed flow, learned noise shrinks the gap between the bound and the
exact value from 0.086 to 0.070 nats; trained together, flow and noise improve the exact
negative log-likelihood from 2.53 to 2.43.

*References:* J. Ho, X. Chen, A. Srinivas, Y. Duan and P. Abbeel, "Flow++: Improving flow-based
generative models with variational dequantization and architecture design", *ICML* (2019), PMLR
97, 2722–2730. `arXiv:1902.00275 <https://arxiv.org/abs/1902.00275>`__. B. Uria, I. Murray and
H. Larochelle, "RNADE: The real-valued neural autoregressive density-estimator", *Advances in
Neural Information Processing Systems* 26, 2175–2183 (2013).
`arXiv:1306.0186 <https://arxiv.org/abs/1306.0186>`__. L. Theis, A. van den Oord and M. Bethge,
"A note on the evaluation of generative models" (2015).
`arXiv:1511.01844 <https://arxiv.org/abs/1511.01844>`__.

.. minigallery:: ../../examples/flows/foundations/plot_21_dequantization.py

2019 -- Invertible residual networks
------------------------------------

Jens Behrmann, Will Grathwohl, Ricky Chen, David Duvenaud and Jörn-Henrik Jacobsen showed
that a residual block :math:`f(x) = x + g(x)` is invertible whenever
:math:`\operatorname{Lip}(g) < 1`, by Banach's fixed point :math:`x \leftarrow y - g(x)`,
and expanded its log-determinant as a power series,

.. math::

   \log\det(I + J_g) = \sum_{k=1}^{\infty} \frac{(-1)^{k+1}}{k}
   \operatorname{tr}\big(J_g^k\big),

whose error after :math:`n` terms is at most
:math:`-d\,\big[\log(1 - L) + \sum_{k=1}^{n} L^k / k\big]` for :math:`L = \operatorname{Lip}(g)`.

*Implementation:* :class:`generativeaikit.flows.systems.iresnet.ResidualFlow` with spectrally
normalized :class:`~generativeaikit.flows.systems.networks.TanhMLP` blocks and
:func:`~generativeaikit.flows.systems.iresnet.power_series_log_det`; the example shows the series
error falling geometrically, faster at Lipschitz constant 0.5 than 0.9. Exact traces of
:math:`J^k` replace the paper's stochastic estimates, which are affordable in 2D.

*References:* J. Behrmann, W. Grathwohl, R. T. Q. Chen, D. Duvenaud and
J.-H. Jacobsen, "Invertible residual networks", *ICML* (2019), PMLR 97, 573–582.
`arXiv:1811.00995 <https://arxiv.org/abs/1811.00995>`__.

.. minigallery:: ../../examples/flows/continuous/plot_11_iresnet.py

2019 -- Augmented neural ODEs
-----------------------------

Solutions of an ODE cannot cross, so a neural ODE on the line keeps the order of its inputs and
cannot represent :math:`x \mapsto -x`; in the plane it cannot separate a disc from the ring
around it with a line. Emilien Dupont, Arnaud Doucet and Yee Whye Teh proved such limits and
removed them by appending coordinates that start at zero,

.. math::

   \frac{d}{dt} \begin{pmatrix} h \\ a \end{pmatrix} = f(h, a, t), \qquad
   h(0) = x, \quad a(0) = 0,

which gives the paths room to pass each other.

*Implementation:* :class:`generativeaikit.flows.systems.augmented.AugmentedODE`, trained by
:func:`~generativeaikit.flows.systems.augmented.fit_ode_map`; ``extra=0`` is the plain model. On
:math:`x \mapsto -x` the plain ODE stops at the order-preserving limit, a mean squared error of
0.34, and one extra coordinate reaches :math:`4 \times 10^{-6}`. On the disc and ring the
accuracy rises from 0.885 to 1. These are regression and classification maps, as in the paper,
not densities.

*References:* E. Dupont, A. Doucet and Y. W. Teh, "Augmented neural ODEs", *Advances in Neural
Information Processing Systems* 32 (2019).
`arXiv:1904.01681 <https://arxiv.org/abs/1904.01681>`__.

.. minigallery:: ../../examples/flows/continuous/plot_22_augmented_ode.py

2019 -- Residual Flows
----------------------

An invertible residual network that cuts its log-determinant series short reports a wrong
likelihood, and training seeks out the networks for which it is most wrong. Ricky Chen, Jens
Behrmann, David Duvenaud and Jörn-Henrik Jacobsen stopped the series at a random term
:math:`N` instead and divided each term by its probability of being reached,

.. math::

   \log\det(I + J_g) = \mathbb{E}_N \sum_{k=1}^{N} \frac{(-1)^{k+1}}{k}
   \frac{\operatorname{tr}(J_g^k)}{P(N \ge k)},

a "Russian roulette" estimator with no bias and a finite expected cost.

*Implementation:* :func:`generativeaikit.flows.systems.iresnet.russian_roulette_log_det`, used in
training by ``ResidualFlow(roulette=p)``. On the moons, flows trained with one and two terms
claim a negative log-likelihood of 0.87 and 1.53 nats when the true values are 1.85 and 1.78.
The roulette claims 1.74, and that is its true value. Traces are exact in 2D; the paper also
estimates them with random vectors, and saves memory with a second series for the gradient.

*References:* R. T. Q. Chen, J. Behrmann, D. Duvenaud and J.-H. Jacobsen, "Residual flows for
invertible generative modeling", *Advances in Neural Information Processing Systems* 32 (2019).
`arXiv:1906.02735 <https://arxiv.org/abs/1906.02735>`__.

.. minigallery:: ../../examples/flows/continuous/plot_23_residual_flows.py

2019 -- Neural spline flows
---------------------------

Conor Durkan, Artur Bekasov, Iain Murray and George Papamakarios replaced the affine map
in a coupling layer by a monotone rational-quadratic spline with :math:`K` bins, whose
value, derivative and inverse are all closed form. On bin :math:`k` with
:math:`\xi = (x - x_k)/w_k` and slope :math:`s_k = h_k / w_k`,

.. math::

   y = y_k + \frac{h_k\big[s_k \xi^2 + \delta_k \xi (1 - \xi)\big]}
   {s_k + (\delta_{k+1} + \delta_k - 2 s_k)\, \xi (1 - \xi)},

and the inverse solves a quadratic.

*Implementation:* :func:`generativeaikit.flows.systems.splines.rq_spline` and
:class:`~generativeaikit.flows.systems.splines.RQSplineCoupling`; on an eight-mode target the
spline flow gets within 0.05 nats of :math:`\log 8` and beats the affine coupling of the
same size.

*References:* C. Durkan, A. Bekasov, I. Murray and G. Papamakarios, "Neural spline
flows", *NeurIPS* (2019). `arXiv:1906.04032 <https://arxiv.org/abs/1906.04032>`__.

.. minigallery:: ../../examples/flows/autoregressive/plot_12_neural_spline_flows.py

2019 -- Boltzmann generators
----------------------------

Frank Noé, Simon Olsson, Jonas Köhler and Hao Wu trained a flow to sample a Boltzmann
distribution :math:`p(x) \propto e^{-u(x)/kT}` directly, mixing maximum likelihood on
samples from one metastable state with reverse KL to the energy,

.. math::

   \mathcal L = -w_{\mathrm{ML}}\, \mathbb E_{\mathrm{data}} \log q(x)
   + w_{\mathrm{KL}}\, \mathbb E_{q}\big[u(x) + \log q(x)\big],

and removed the remaining bias with importance weights :math:`e^{-u(x)}/q(x)`, which
give free-energy differences between states the data never visited.

*Implementation:* :func:`generativeaikit.flows.systems.boltzmann.fit_boltzmann` and
:func:`~generativeaikit.flows.systems.boltzmann.reweight` on
:func:`~generativeaikit.flows.systems.energies.double_well_energy`, with the exact free energy
from :func:`~generativeaikit.flows.systems.boltzmann.double_well_free_energy`. Trained on the left
well only, the flow finds the right one and estimates :math:`\Delta F` within 0.15. The
molecular systems of the paper are out of scope; the statistical mechanics is in
`physicskit <https://cpoli.github.io/physicskit/history/statphys_breakthroughs.html>`__.

*References:* F. Noé, S. Olsson, J. Köhler and H. Wu, "Boltzmann generators: Sampling
equilibrium states of many-body systems with deep learning", *Science* 365(6457),
eaaw1147 (2019). `DOI <https://doi.org/10.1126/science.aaw1147>`__.

.. minigallery:: ../../examples/flows/variational/plot_13_boltzmann_generators.py

2020 -- Flows on tori and spheres
---------------------------------

Angles and directions have no edge, but a flow on :math:`\mathbb{R}^d` gives them one. Danilo
Jimenez Rezende, George Papamakarios, Sébastien Racanière, Michael Albergo, Gurtej Kanwar,
Phiala Shanahan and Kyle Cranmer built flows from maps of the circle onto itself, among them
the Möbius map

.. math::

   h_w(z) = \frac{1 - |w|^2}{|z - w|^2}\,(z - w) - w, \qquad |z| = 1, \quad |w| < 1,

and coupled circles into tori and spheres. In the same year Emile Mathieu and Maximilian Nickel
ran continuous flows on manifolds, and in 2023 Ricky Chen and Yaron Lipman trained those
without solving the ODE, by regressing on the velocities of geodesics.

*Implementation:* :class:`generativeaikit.flows.systems.manifolds.TorusFlow` and, for Riemannian
flow matching, :class:`~generativeaikit.flows.systems.manifolds.SphereField` with
:func:`~generativeaikit.flows.systems.manifolds.fit_sphere_matching`. On two angles with a cluster
across the seam, the torus flow keeps a total mass of 1.000 and a flat RealNVP puts only 0.946 on
the torus, with a worse negative log-likelihood (1.98 against 1.78 nats). On the sphere the
learned density also integrates to one. The recursive sphere flows of the first paper are left
out.

*References:* D. J. Rezende, G. Papamakarios, S. Racanière, M. S. Albergo, G. Kanwar,
P. E. Shanahan and K. Cranmer, "Normalizing flows on tori and spheres", *ICML* (2020), PMLR 119,
8083–8092. `arXiv:2002.02428 <https://arxiv.org/abs/2002.02428>`__. E. Mathieu and M. Nickel,
"Riemannian continuous normalizing flows", *Advances in Neural Information Processing Systems*
33 (2020). `arXiv:2006.10605 <https://arxiv.org/abs/2006.10605>`__. R. T. Q. Chen and
Y. Lipman, "Flow matching on general geometries", *ICLR* (2024).
`arXiv:2302.03660 <https://arxiv.org/abs/2302.03660>`__.

.. minigallery:: ../../examples/flows/matching/plot_24_tori_spheres.py

2020 -- Equivariant flows
-------------------------

The energy of identical particles does not change when they are rotated, moved or relabelled.
Jonas Köhler, Leon Klein and Frank Noé showed that an invariant base and a map that commutes
with the symmetry give an invariant density, and met both conditions with a continuous flow of
pairwise radial forces,

.. math::

   v_i = \sum_{j \ne i} \varphi(|x_i - x_j|, t)\,(x_i - x_j),

whose divergence is known in closed form. Removing the centre of mass takes care of
translations.

*Implementation:* :class:`generativeaikit.flows.systems.equivariant.EquivariantFlow`, with the
paper's four particles in a pairwise double well
(:func:`~generativeaikit.flows.systems.equivariant.particle_energy`). From 100 configurations the
equivariant flow reaches a negative log-likelihood of 8.43 nats in training and 8.45 held out.
A plain continuous flow with fifteen times the parameters reaches 5.02 and 19.63: it has
memorized the sample. Rotating and relabelling changes the equivariant log-density only by
rounding error.

*References:* J. Köhler, L. Klein and F. Noé, "Equivariant flows: Exact likelihood generative
learning for symmetric densities", *ICML* (2020), PMLR 119, 5361–5370.
`arXiv:2006.02425 <https://arxiv.org/abs/2006.02425>`__.

.. minigallery:: ../../examples/flows/continuous/plot_25_equivariant_flows.py

2022 -- Flow matching
---------------------

Yaron Lipman, Ricky Chen, Heli Ben-Hamu, Maximilian Nickel and Matt Le trained a
continuous flow without simulating it. The marginal velocity is intractable, but
regressing on a *conditional* one has the same gradient,

.. math::

   \mathcal L = \mathbb E_{t, x_0, x_1}
   \big\| v_\theta(x_t, t) - \big(x_1 - (1 - \sigma_{\min}) x_0\big) \big\|^2,
   \qquad x_t = \big(1 - (1 - \sigma_{\min}) t\big) x_0 + t\, x_1 .

*Implementation:* :func:`generativeaikit.flows.systems.matching.fit_matching` with
``method="fm"`` and :func:`~generativeaikit.flows.systems.matching.matching_targets`; samples come
from :func:`~generativeaikit.flows.systems.matching.integrate`, and wrapping the field in a ``CNF``
gives an exact density that integrates to one on a grid.
:func:`~generativeaikit.flows.systems.matching.steps_report` measures straightness and the error
of few-step Euler solves against a fine RK4 solve.

*References:* Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel and M. Le, "Flow matching
for generative modeling", *ICLR* (2023).
`arXiv:2210.02747 <https://arxiv.org/abs/2210.02747>`__.

.. minigallery:: ../../examples/flows/matching/plot_14_flow_matching.py

2022 -- Rectified flow
----------------------

Xingchao Liu, Chengyue Gong and Qiang Liu trained the straight-line velocity
:math:`x_1 - x_0`, then *reflowed*: they paired each noise point with the sample the
learned ODE sends it to and trained again,

.. math::

   (x_0, x_1) \;\to\; \big(x_0, \mathrm{ODE}_v(x_0)\big), \qquad
   S(v) = \mathbb E \int_0^1 \big\| (x_1 - x_0) - v(x_t, t) \big\|^2 dt,

which never increases transport cost and drives the straightness :math:`S` towards zero,
so one Euler step suffices.

*Implementation:* ``method="rectified"`` and
:func:`~generativeaikit.flows.systems.matching.reflow_pairs`. One reflow round drops the
straightness from 0.84 to 0.003 and the steps needed for an Euler error below 0.1 from 16
to 1.

*References:* X. Liu, C. Gong and Q. Liu, "Flow straight and fast: Learning to generate
and transfer data with rectified flow", *ICLR* (2023).
`arXiv:2209.03003 <https://arxiv.org/abs/2209.03003>`__.

.. minigallery:: ../../examples/flows/matching/plot_15_rectified_flow.py

2022 -- Stochastic interpolants
-------------------------------

Michael Albergo and Eric Vanden-Eijnden framed the same idea for any interpolant
:math:`x_t = I(t, x_0, x_1)` between the two distributions: the velocity
:math:`\mathbb E[\partial_t I \mid x_t]` transports one into the other. Their
trigonometric interpolant, optionally with a latent noise term, is

.. math::

   x_t = \cos\!\big(\tfrac{\pi t}{2}\big) x_0 + \sin\!\big(\tfrac{\pi t}{2}\big) x_1
   + \gamma(t)\, z, \qquad \gamma(t) = \sigma\, t (1 - t).

*Implementation:* ``method="trig"`` in
:func:`~generativeaikit.flows.systems.matching.matching_targets`, whose velocity target the
example checks by finite differences, compared with the linear path on straightness. The
straightness measure is taken against each method's own path, so it says how
deterministic the learned field is, not which path is shorter.

*References:* M. S. Albergo and E. Vanden-Eijnden, "Building normalizing flows with
stochastic interpolants", *ICLR* (2023).
`arXiv:2209.15571 <https://arxiv.org/abs/2209.15571>`__.

.. minigallery:: ../../examples/flows/matching/plot_16_stochastic_interpolants.py

2023 -- Minibatch optimal transport flow matching
-------------------------------------------------

Alexander Tong and colleagues kept the independent-coupling regression but re-paired each
minibatch by optimal transport before computing targets,

.. math::

   \pi^\star = \arg\min_{\pi \in S_n} \sum_i \|x_0^{(i)} - x_1^{(\pi(i))}\|^2,
   \qquad x_t = (1 - t)\, x_0 + t\, x_1^{(\pi^\star)} + \sigma \varepsilon,

so the conditional paths cross less, the marginal field is straighter, and few-step
samples improve without a second training round.

*Implementation:* :func:`generativeaikit.flows.systems.matching.ot_pairing` solves the assignment
with :func:`~generativeaikit.flows.utils.linear_assignment` (Hungarian algorithm, checked against
brute-force permutations), and ``method="otcfm"`` trains on the pairs. At batch 128
straightness drops from 0.78 to 0.004.

*References:* A. Tong, K. Fatras, N. Malkin, G. Huguet, Y. Zhang, J. Rector-Brooks,
G. Wolf and Y. Bengio, "Improving and generalizing flow-based generative models with
minibatch optimal transport", *Transactions on Machine Learning Research* (2024).
`arXiv:2302.00482 <https://arxiv.org/abs/2302.00482>`__.

.. minigallery:: ../../examples/flows/matching/plot_17_ot_cfm.py

2024 -- Logit-normal timestep sampling
--------------------------------------

Patrick Esser and colleagues scaled rectified flows to text-to-image transformers and
compared distributions for the training time :math:`t`. Uniform times waste effort near
the endpoints, where the velocity is easy to predict; their best choice was the
logit-normal,

.. math::

   t = \sigma(m + s\,\varepsilon), \qquad
   \pi(t) = \frac{1}{s\sqrt{2\pi}}\, \frac{1}{t(1 - t)}
   \exp\!\Big(-\frac{(\operatorname{logit} t - m)^2}{2 s^2}\Big).

*Implementation:* :func:`generativeaikit.flows.systems.matching.sample_times` with
``"logit_normal"``, passed to ``fit_matching`` as ``times``; the example checks the
sampler's histogram against the density. On a 2D toy with 600 training steps uniform
times give the better samples, and the example reports that rather than claiming the
paper's image-scale gain.

*References:* P. Esser, S. Kulal, A. Blattmann, R. Entezari, J. Müller, H. Saini,
Y. Levi, D. Lorenz, A. Sauer, F. Boesel, D. Podell, T. Dockhorn, Z. English and
R. Rombach, "Scaling rectified flow transformers for high-resolution image synthesis",
*ICML* (2024), PMLR 235, 12606–12633.
`arXiv:2403.03206 <https://arxiv.org/abs/2403.03206>`__.

.. minigallery:: ../../examples/flows/matching/plot_18_logit_normal.py
