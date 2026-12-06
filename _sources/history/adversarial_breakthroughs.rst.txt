Adversarial networks: breakthroughs
===================================

.. include:: /_generated/nav/adversarial.rst

.. epigraph::

   "What I cannot create, I do not understand."
   -- Richard P. Feynman, on his Caltech blackboard at his death, 1988

An adversarial model learns a distribution without ever writing down its
density. A generator :math:`G` maps noise :math:`z` to samples, and a second
network judges them; the generator improves by fooling the judge. The idea
has a precursor in Schmidhuber's predictability minimization of 1992, where
code units learn to be unpredictable from each other, and took its modern
form in Goodfellow's GAN of 2014. What followed was mostly a struggle with
the training game. The theory (f-GAN, WGAN) asked which distance the
discriminator measures; the practice (DCGAN, feature matching, unrolling,
gradient penalties, two time-scales, spectral normalization, R1) asked why
simultaneous gradient descent on a min-max problem circles, diverges or
collapses onto a few modes, and how to stop it. Once training was stable,
the architectures grew: conditional and image-to-image models, progressive
growing, style-based generators, truncation to trade diversity for quality,
and finally VQGAN, where the adversarial loss became the sharpening term of
a tokenizer for transformers rather than a generator in its own right.

This chronology traces the ideas behind :mod:`generativeaikit.adversarial`. Most
training dynamics are shown on a ring of eight 2D Gaussians, where a run
takes seconds and *mode coverage* (how many modes have their share of
samples) can be counted exactly; the image models use 8x8 synthetic digits
and shapes. Quality is judged here by sample grids, mode counts and the
distance to the nearest real image; the Fréchet inception distance belongs
to :mod:`generativeaikit.evaluation`. The optimization background (saddle points,
game dynamics) is taught in mathematicskit.

.. contents:: Timeline
   :local:
   :depth: 1

1992 -- Predictability minimization
-----------------------------------

Jürgen Schmidhuber wanted *factorial codes*: binary code units that are
statistically independent, so that the code's joint distribution is the
product of its marginals. Each code unit :math:`y_i` is paired with a
predictor :math:`P_i` that tries to guess it from the other units, while the
encoder tries to make that guess fail. With predictors minimizing and the
encoder maximizing the same error,

.. math::

   \max_{\text{encoder}} \min_{P} \; \sum_i \mathbb{E}\big[(P_i(y_{-i}) - y_i)^2\big],

the only stable outcome is a code whose units carry no information about
each other. The two-player structure, one network learning against another,
is the one GANs later used for generation.

*Implementation:* :func:`generativeaikit.adversarial.systems.predictability.predictability_minimization`
trains a sigmoid encoder against linear predictors on inputs built from
independent binary factors, and the example measures the multi-information
of the code with :func:`generativeaikit.adversarial.utils.multi_information`. The
paper's variance terms and its several objective variants are reduced to one
reconstruction weight. Whether PM is "the first GAN" is disputed: it learns
a code, not a sampler, and there is no generator of new data.

*References:* J. Schmidhuber, "Learning factorial codes by predictability
minimization", *Neural Computation* 4(6), 863-879 (1992),
`DOI <https://doi.org/10.1162/neco.1992.4.6.863>`__.

.. minigallery:: ../../examples/adversarial/foundations/plot_01_predictability_minimization.py

2014 -- Generative adversarial networks
---------------------------------------

Ian Goodfellow and colleagues let a generator :math:`G(z)` and a
discriminator :math:`D(x) \in (0, 1)` play

.. math::

   \min_G \max_D \; \mathbb{E}_{x \sim P_r}[\log D(x)]
   + \mathbb{E}_{z}[\log(1 - D(G(z)))].

For a fixed generator with density :math:`p_g` the best discriminator is
:math:`D^*(x) = p_r / (p_r + p_g)`, and substituting it leaves
:math:`2\,\mathrm{JS}(P_r \| P_g) - \log 4`: the generator minimizes the
Jensen-Shannon divergence. Because :math:`\log(1 - D)` has a vanishing
gradient when the discriminator wins, the paper trains the generator on the
*non-saturating* loss :math:`-\log D(G(z))` instead.

*Implementation:* :func:`generativeaikit.adversarial.systems.gan.optimal_discriminator`,
:func:`~generativeaikit.adversarial.systems.gan.gan_value` and
:func:`~generativeaikit.adversarial.systems.gan.jensen_shannon` check the identity on
discrete distributions; :func:`~generativeaikit.adversarial.systems.gan.train_gan`
trains small MLPs on the ring with one discriminator step per generator step
and Adam, as most later work did, instead of the paper's SGD with momentum.
:func:`generativeaikit.adversarial.utils.mode_coverage` counts modes.

*References:* I. Goodfellow et al., "Generative adversarial nets", *NeurIPS*
(2014), `arXiv:1406.2661 <https://arxiv.org/abs/1406.2661>`__.

.. minigallery:: ../../examples/adversarial/foundations/plot_02_gan.py

2014 -- Conditional GANs
------------------------

Mehdi Mirza and Simon Osindero fed side information :math:`y`, such as a
class label, to both players:

.. math::

   \min_G \max_D \; \mathbb{E}_{(x, y)}[\log D(x \mid y)]
   + \mathbb{E}_{z, y}[\log(1 - D(G(z \mid y) \mid y))].

The generator can then be asked for a particular class, and the
discriminator rejects samples that are realistic but of the wrong class.

*Implementation:* :func:`generativeaikit.adversarial.systems.gan.condition` appends a
one-hot label to the latent (for the generator) and as constant image planes
(for the discriminator); :func:`~generativeaikit.adversarial.systems.gan.train_gan`
with ``num_classes`` trains convolutional networks on 8x8 digits, and the
example checks the requested label with a nearest-neighbour classifier. The
paper used MLPs on MNIST.

*References:* M. Mirza and S. Osindero, "Conditional generative adversarial
nets" (2014), `arXiv:1411.1784 <https://arxiv.org/abs/1411.1784>`__.

.. minigallery:: ../../examples/adversarial/images/plot_03_conditional_gan.py

2015 -- Deep convolutional GANs
-------------------------------

Alec Radford, Luke Metz and Soumith Chintala found an architecture recipe
that made convolutional GANs train reliably: strided convolutions instead of
pooling, transposed convolutions to upsample, batch normalization in both
networks, ReLU in the generator, leaky ReLU in the discriminator and Adam
with :math:`\beta_1 = 0.5`. Batch normalization standardizes each channel
over the batch,

.. math::

   \hat h = \gamma \, \frac{h - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} + \beta,

which keeps the generator's activations from drifting while the target
moves.

*Implementation:* :class:`generativeaikit.adversarial.systems.networks.ConvGenerator`
and :class:`~generativeaikit.adversarial.systems.networks.ConvDiscriminator` follow
the recipe at 8x8, with nearest-neighbour upsampling plus a convolution in
place of transposed convolutions (the engine has none) and the domain's own
:class:`~generativeaikit.adversarial.systems.networks.BatchNorm`.

*References:* A. Radford, L. Metz and S. Chintala, "Unsupervised
representation learning with deep convolutional generative adversarial
networks", *ICLR* (2016), `arXiv:1511.06434 <https://arxiv.org/abs/1511.06434>`__.

.. minigallery:: ../../examples/adversarial/images/plot_04_dcgan.py

2016 -- f-GAN
-------------

Sebastian Nowozin, Botond Cseke and Ryota Tomioka showed that the GAN is
one member of a family. Any f-divergence has a variational lower bound
through the convex conjugate :math:`f^*`,

.. math::

   D_f(P \| Q) \ge \sup_T \; \mathbb{E}_{x \sim P}[T(x)] - \mathbb{E}_{x \sim Q}[f^*(T(x))],

with equality at :math:`T = f'(p/q)`. A discriminator that outputs
:math:`T` and a generator that minimizes the bound give a GAN for the KL,
reverse KL, Pearson :math:`\chi^2`, Hellinger or Jensen-Shannon divergence.

*Implementation:* :func:`generativeaikit.adversarial.systems.divergences.conjugate`,
:func:`~generativeaikit.adversarial.systems.divergences.output_activation` and
:func:`~generativeaikit.adversarial.systems.divergences.variational_bound` implement
the paper's table; :func:`~generativeaikit.adversarial.systems.divergences.estimate_divergence`
fits the critic between two 1D Gaussians and compares with the closed-form
:func:`~generativeaikit.adversarial.systems.divergences.f_divergence`.

*References:* S. Nowozin, B. Cseke and R. Tomioka, "f-GAN: training
generative neural samplers using variational divergence minimization",
*NeurIPS* (2016), `arXiv:1606.00709 <https://arxiv.org/abs/1606.00709>`__.

.. minigallery:: ../../examples/adversarial/foundations/plot_05_f_gan.py

2016 -- Feature matching and minibatch discrimination
-----------------------------------------------------

Tim Salimans and colleagues collected heuristics against *mode collapse*,
where the generator maps most of its noise onto a few outputs. Feature
matching trains the generator to match the mean of an intermediate
discriminator feature :math:`f`,

.. math::

   \mathcal{L}_G = \big\| \mathbb{E}_{x \sim P_r} f(x) - \mathbb{E}_z f(G(z)) \big\|^2,

and minibatch discrimination gives the discriminator, for each sample, its
similarities :math:`o(x_i)_b = \sum_j \exp(-\|M_{i,b} - M_{j,b}\|_1)` to the
rest of the batch, so that a batch of near-copies is easy to reject.

*Implementation:* :func:`generativeaikit.adversarial.systems.feature_matching.feature_matching_loss`
and :class:`~generativeaikit.adversarial.systems.feature_matching.MinibatchDiscrimination`
inside :class:`~generativeaikit.adversarial.systems.feature_matching.MinibatchCritic`.
On the ring, feature matching alone does not cover the modes (matching one
mean leaves the spread free), and minibatch discrimination helps on some
seeds and not others; the example reports both.

*References:* T. Salimans et al., "Improved techniques for training GANs",
*NeurIPS* (2016), `arXiv:1606.03498 <https://arxiv.org/abs/1606.03498>`__.

.. minigallery:: ../../examples/adversarial/dynamics/plot_06_minibatch_discrimination.py

2016 -- Unrolled GANs
---------------------

Luke Metz, Ben Poole, David Pfau and Jascha Sohl-Dickstein let the generator
anticipate the discriminator. The generator's loss is evaluated after
:math:`K` simulated discriminator steps,

.. math::

   \theta_D^{k+1} = \theta_D^k + \eta \, \nabla_{\theta_D} V(\theta_G, \theta_D^k),
   \qquad \mathcal{L}_G^{(K)}(\theta_G) = V(\theta_G, \theta_D^K(\theta_G)),

so a move onto a single mode, which the discriminator would punish next,
already looks bad. The full method differentiates through the :math:`K`
steps.

*Implementation:* :func:`generativeaikit.adversarial.systems.unrolled.unrolled_surrogate`
and :func:`~generativeaikit.adversarial.systems.unrolled.unrolled_gradient`, with
``unroll`` in :func:`~generativeaikit.adversarial.systems.gan.train_gan`, use the
first-order version that holds :math:`\theta_D^K` fixed when taking the
generator gradient (the engine has no second derivatives through optimizer
steps). At this scale it gave no reliable gain in coverage over plain
training.

*References:* L. Metz, B. Poole, D. Pfau and J. Sohl-Dickstein, "Unrolled
generative adversarial networks", *ICLR* (2017),
`arXiv:1611.02163 <https://arxiv.org/abs/1611.02163>`__.

.. minigallery:: ../../examples/adversarial/dynamics/plot_07_unrolled_gan.py

2017 -- Wasserstein GAN
-----------------------

Martin Arjovsky, Soumith Chintala and Léon Bottou noticed that for
distributions on disjoint low-dimensional supports the Jensen-Shannon
divergence is constant, :math:`\log 2`, and gives no gradient. The
Wasserstein-1 distance still shrinks as the supports approach, and by
Kantorovich-Rubinstein duality

.. math::

   W_1(P_r, P_g) = \sup_{\|f\|_L \le 1} \; \mathbb{E}_{x \sim P_r}[f(x)] - \mathbb{E}_{x \sim P_g}[f(x)],

so a *critic* :math:`f` kept 1-Lipschitz, here by clipping its weights to
:math:`[-c, c]`, estimates it.

*Implementation:* :func:`generativeaikit.adversarial.systems.divergences.parallel_lines`
reproduces the paper's two parallel segments in closed form;
:func:`~generativeaikit.adversarial.systems.divergences.estimate_wasserstein` checks a
clipped critic against :func:`~generativeaikit.adversarial.systems.divergences.wasserstein_1d`,
and :func:`~generativeaikit.adversarial.systems.gan.train_gan` with
``loss="wasserstein"``, ``n_critic=5``, ``weight_clip`` and RMSProp trains on
the ring.

*References:* M. Arjovsky, S. Chintala and L. Bottou, "Wasserstein
generative adversarial networks", *ICML* (2017),
`arXiv:1701.07875 <https://arxiv.org/abs/1701.07875>`__.

.. minigallery:: ../../examples/adversarial/dynamics/plot_08_wgan.py

2017 -- WGAN with gradient penalty
----------------------------------

Ishaan Gulrajani and colleagues replaced weight clipping, which pushes the
critic towards simple functions, with a soft constraint on its gradient
along lines between real and fake points:

.. math::

   \mathcal{L}_D = \mathbb{E}[f(\tilde x)] - \mathbb{E}[f(x)]
   + \lambda \, \mathbb{E}_{\hat x}\big[(\|\nabla_{\hat x} f(\hat x)\|_2 - 1)^2\big],
   \qquad \hat x = \epsilon x + (1 - \epsilon) \tilde x.

The optimal critic has gradient norm 1 almost everywhere on those lines,
so the penalty does not bias it.

*Implementation:* :func:`generativeaikit.adversarial.systems.networks.gradient_penalty`
needs the gradient of an input gradient; the engine has no double backward,
so the penalty's gradient is written out for the leaky-ReLU
:class:`~generativeaikit.adversarial.systems.networks.Critic` and checked against
finite differences. On the ring, :math:`\lambda = 0.1` works and the paper's
:math:`\lambda = 10` over-constrains these tiny critics.

*References:* I. Gulrajani, F. Ahmed, M. Arjovsky, V. Dumoulin and A.
Courville, "Improved training of Wasserstein GANs", *NeurIPS* (2017),
`arXiv:1704.00028 <https://arxiv.org/abs/1704.00028>`__.

.. minigallery:: ../../examples/adversarial/dynamics/plot_09_wgan_gp.py

2017 -- Two time-scale update rule
----------------------------------

Martin Heusel and colleagues proved that GAN training converges to a local
Nash equilibrium under stochastic approximation if the two players use
learning rates on different time-scales,

.. math::

   \sum_n a_n = \sum_n b_n = \infty, \qquad \sum_n a_n^2, \ \sum_n b_n^2 < \infty,
   \qquad \frac{a_n}{b_n} \to 0,

with :math:`a_n` for the generator and :math:`b_n` for the discriminator,
so that the discriminator is effectively at its optimum for the current
generator. In practice this became a fixed discriminator rate a few times
larger than the generator's. The same paper introduced the FID.

*Implementation:* ``lr_g`` and ``lr_d`` in
:func:`generativeaikit.adversarial.systems.gan.train_gan`; the example sweeps their
ratio on the ring and on the two-parameter
:func:`~generativeaikit.adversarial.systems.games.quadratic_game`. Constant rates
replace the decaying schedules of the proof.

*References:* M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler and S.
Hochreiter, "GANs trained by a two time-scale update rule converge to a
local Nash equilibrium", *NeurIPS* (2017),
`arXiv:1706.08500 <https://arxiv.org/abs/1706.08500>`__.

.. minigallery:: ../../examples/adversarial/dynamics/plot_10_ttur.py

2017 -- pix2pix
---------------

Phillip Isola, Jun-Yan Zhu, Tinghui Zhou and Alexei Efros trained a
conditional GAN to translate paired images, such as edges to photos, with a
U-Net generator and a *PatchGAN* discriminator that classifies every
:math:`N \times N` patch:

.. math::

   G^* = \arg\min_G \max_D \; \mathcal{L}_{\text{cGAN}}(G, D)
   + \lambda \, \mathbb{E}_{x, y}\big[\|y - G(x)\|_1\big].

The L1 term gets the low frequencies right; the patch discriminator only
has to judge local texture, and has few parameters.

*Implementation:* :class:`generativeaikit.adversarial.systems.translation.UNet`,
:class:`~generativeaikit.adversarial.systems.translation.PatchDiscriminator` and
:func:`~generativeaikit.adversarial.systems.translation.train_pix2pix` map shape
outlines (:func:`generativeaikit.adversarial.utils.outlines`) to filled masks at 8x8;
:func:`~generativeaikit.adversarial.systems.translation.receptive_field` gives the
patch size, checked by back-propagating one logit. The U-Net has two levels
and no dropout noise.

*References:* P. Isola, J.-Y. Zhu, T. Zhou and A. A. Efros, "Image-to-image
translation with conditional adversarial networks", *CVPR* (2017),
`arXiv:1611.07004 <https://arxiv.org/abs/1611.07004>`__.

.. minigallery:: ../../examples/adversarial/images/plot_11_pix2pix.py

2017 -- CycleGAN
----------------

Jun-Yan Zhu, Taesung Park, Phillip Isola and Alexei Efros removed the need
for pairs. Two generators :math:`G: X \to Y` and :math:`F: Y \to X`, each
with its own discriminator, are tied by a *cycle-consistency* loss,

.. math::

   \mathcal{L}_{\text{cyc}} = \mathbb{E}_x\big[\|F(G(x)) - x\|_1\big]
   + \mathbb{E}_y\big[\|G(F(y)) - y\|_1\big],

so a translation must keep enough of its input to be undone.

*Implementation:* :func:`generativeaikit.adversarial.systems.translation.train_cyclegan`
translates 8x8 digits to inverted digits from unpaired sets, with small
U-Nets and patch discriminators and the least-squares loss replaced by the
non-saturating one. Cycle consistency does not pin down *which* invertible
map is learned: on one seed the generator finds the pixel inversion, on
another a different map with the same cycle error.

*References:* J.-Y. Zhu, T. Park, P. Isola and A. A. Efros, "Unpaired
image-to-image translation using cycle-consistent adversarial networks",
*ICCV* (2017), `arXiv:1703.10593 <https://arxiv.org/abs/1703.10593>`__.

.. minigallery:: ../../examples/adversarial/images/plot_12_cyclegan.py

2017 -- Progressive growing of GANs
-----------------------------------

Tero Karras, Timo Aila, Samuli Laine and Jaakko Lehtinen trained both
networks at 4x4 first and added layers for each doubling of resolution,
fading each new block in:

.. math::

   x_{\text{out}} = (1 - \alpha) \, \mathrm{up}(x_{\text{old}}) + \alpha \, x_{\text{new}},
   \qquad \alpha: 0 \to 1.

The paper also added a *minibatch standard deviation* channel to the
discriminator, the mean over features of the batch's standard deviation, so
that a batch with too little variety is easy to spot.

*Implementation:* :func:`generativeaikit.adversarial.systems.progressive.train_progressive`,
:func:`~generativeaikit.adversarial.systems.progressive.fade_in` and
:func:`~generativeaikit.adversarial.systems.progressive.minibatch_stddev` grow from 4x4
to 8x8 in three phases, without the equalized learning rate and pixel norm
of the paper. At 8x8 the gain over training directly is not visible; the
method pays off at resolutions this domain cannot reach.

*References:* T. Karras, T. Aila, S. Laine and J. Lehtinen, "Progressive
growing of GANs for improved quality, stability, and variation", *ICLR*
(2018), `arXiv:1710.10196 <https://arxiv.org/abs/1710.10196>`__.

.. minigallery:: ../../examples/adversarial/images/plot_13_progressive_growing.py

2018 -- Spectral normalization
------------------------------

Takeru Miyato, Toshiki Kataoka, Masanori Koyama and Yuichi Yoshida bounded
the discriminator's Lipschitz constant layer by layer. Each weight matrix
is divided by its largest singular value, estimated with one step of power
iteration per training step,

.. math::

   \bar W = W / \sigma(W), \qquad
   v \leftarrow \frac{W^\top u}{\|W^\top u\|}, \quad u \leftarrow \frac{W v}{\|W v\|},
   \quad \sigma(W) \approx u^\top W v,

so that with 1-Lipschitz activations the whole network is at most
1-Lipschitz. The cost is one matrix-vector product per layer.

*Implementation:* :class:`generativeaikit.adversarial.systems.networks.Critic` with
``spectral_norm=True`` and :func:`~generativeaikit.adversarial.systems.networks.power_iteration`,
whose estimate is recorded in :class:`~generativeaikit.adversarial.core.base.SpectralNorm`
and checked against :func:`numpy.linalg.svd`. On the ring it helps the
Wasserstein loss and makes little difference with the hinge loss.

*References:* T. Miyato, T. Kataoka, M. Koyama and Y. Yoshida, "Spectral
normalization for generative adversarial networks", *ICLR* (2018),
`arXiv:1802.05957 <https://arxiv.org/abs/1802.05957>`__.

.. minigallery:: ../../examples/adversarial/dynamics/plot_14_spectral_norm.py

2018 -- R1 regularization and the Dirac-GAN
-------------------------------------------

Lars Mescheder, Andreas Geiger and Sebastian Nowozin studied convergence on
the smallest possible GAN: data at 0, a generator at :math:`\theta` and a
linear discriminator :math:`D(x) = \psi x`. Without regularization the
Jacobian of the gradient field at the equilibrium has purely imaginary
eigenvalues and simultaneous gradient descent spirals outwards. Penalizing
the discriminator's gradient on real data,

.. math::

   R_1(\psi) = \frac{\gamma}{2} \, \mathbb{E}_{x \sim P_r}\big[\|\nabla_x D_\psi(x)\|^2\big],
   \qquad \lambda_\pm = \frac{-\gamma \pm \sqrt{\gamma^2 - 4 f'(0)^2}}{2},

moves both eigenvalues into the left half-plane and makes the equilibrium
locally convergent.

*Implementation:* :func:`generativeaikit.adversarial.systems.games.dirac_gan`,
:func:`~generativeaikit.adversarial.systems.games.dirac_field` and
:func:`~generativeaikit.adversarial.systems.games.dirac_jacobian` (eigenvalues tested
against the closed form) and :func:`~generativeaikit.adversarial.systems.networks.r1_penalty`
in :func:`~generativeaikit.adversarial.systems.gan.train_gan`. On the ring the
unregularized GAN already covers every mode, so the ring run only shows that
the penalized GAN trains.

*References:* L. Mescheder, A. Geiger and S. Nowozin, "Which training
methods for GANs do actually converge?", *ICML* (2018),
`arXiv:1801.04406 <https://arxiv.org/abs/1801.04406>`__.

.. minigallery:: ../../examples/adversarial/dynamics/plot_15_r1_dirac_gan.py

2018 -- Style-based generators
------------------------------

Tero Karras, Samuli Laine and Timo Aila fed the latent code to every layer
instead of the input. A mapping network gives :math:`w = f(z)`; synthesis
starts from a learned constant, and adaptive instance normalization
re-styles each feature map before every convolution:

.. math::

   \mathrm{AdaIN}(x_i, y) = y_{s,i} \, \frac{x_i - \mu(x_i)}{\sigma(x_i)} + y_{b,i},
   \qquad (y_s, y_b) = A(w).

Mixing codes across layers separates coarse attributes from fine ones, and
the learned :math:`w`-space is less entangled than :math:`z`-space.

*Implementation:* :class:`generativeaikit.adversarial.systems.stylegan.StyleGenerator`,
:class:`~generativeaikit.adversarial.systems.stylegan.MappingNetwork`,
:func:`~generativeaikit.adversarial.systems.stylegan.adain` and
:func:`~generativeaikit.adversarial.systems.stylegan.style_mix`, with two styled
layers at 8x8 and no noise inputs. Against a plain discriminator this small
generator collapses to one digit; with ``minibatch_std=True`` in
:class:`~generativeaikit.adversarial.systems.networks.ConvDiscriminator` (the
statistic of progressive growing, which StyleGAN also used) it covers all
ten.

*References:* T. Karras, S. Laine and T. Aila, "A style-based generator
architecture for generative adversarial networks", *CVPR* (2019),
`arXiv:1812.04948 <https://arxiv.org/abs/1812.04948>`__.

.. minigallery:: ../../examples/adversarial/images/plot_16_stylegan.py

2018 -- Truncation and large-scale GANs
---------------------------------------

Andrew Brock, Jeff Donahue and Karen Simonyan scaled class-conditional GANs
to ImageNet (BigGAN) and found a dial for the quality-diversity trade-off:
sample the latent from a *truncated* normal, resampling any entry with
:math:`|z_i| > a`. StyleGAN's version shrinks codes towards the mean
:math:`\bar w`,

.. math::

   w' = \bar w + \psi \, (w - \bar w), \qquad 0 \le \psi \le 1,
   \qquad \operatorname{Var}(z_i \mid |z_i| \le a) = 1 - \frac{2 a \phi(a)}{2 \Phi(a) - 1}.

Smaller :math:`a` or :math:`\psi` gives more typical, less varied samples;
at :math:`\psi = 0` every sample is the same image.

*Implementation:* :func:`generativeaikit.adversarial.systems.truncation.truncated_normal`,
:func:`~generativeaikit.adversarial.systems.truncation.truncated_normal_variance`,
:func:`~generativeaikit.adversarial.systems.truncation.truncate_w` and
:func:`~generativeaikit.adversarial.systems.truncation.pairwise_diversity`, applied to
the StyleGAN of the previous entry. The diversity side of the trade-off is
reproduced; the quality side is not, because this small generator has no
poorly trained tails for truncation to remove.

*References:* A. Brock, J. Donahue and K. Simonyan, "Large scale GAN
training for high fidelity natural image synthesis", *ICLR* (2019),
`arXiv:1809.11096 <https://arxiv.org/abs/1809.11096>`__.

.. minigallery:: ../../examples/adversarial/images/plot_17_truncation.py

2020 -- VQGAN
-------------

Patrick Esser, Robin Rombach and Björn Ommer trained a vector-quantized
autoencoder with a patch discriminator and a perceptual loss, so that a
small grid of discrete codes could be decoded into sharp images:

.. math::

   z_q = \arg\min_{e_k} \|\hat z - e_k\|, \qquad
   \mathcal{L} = \|x - \hat x\|_1 + \|\mathrm{sg}[\hat z] - z_q\|^2
   + \beta \|\hat z - \mathrm{sg}[z_q]\|^2 + \lambda \, \mathcal{L}_{\text{GAN}}.

A transformer then models the code sequence autoregressively. The
adversarial loss had become a component of a tokenizer rather than the
generative model itself.

*Implementation:* :class:`generativeaikit.adversarial.systems.vqgan.VQAutoencoder`,
:func:`~generativeaikit.adversarial.systems.vqgan.vector_quantize` (straight-through
gradients, tested), :func:`~generativeaikit.adversarial.systems.vqgan.nearest_codes`
and :func:`~generativeaikit.adversarial.systems.vqgan.train_vqgan`, with a fixed GAN
weight instead of the adaptive one, no perceptual loss, and no transformer
stage (which belongs to :mod:`generativeaikit.multimodal`).

*References:* P. Esser, R. Rombach and B. Ommer, "Taming transformers for
high-resolution image synthesis", *CVPR* (2021),
`arXiv:2012.09841 <https://arxiv.org/abs/2012.09841>`__.

.. minigallery:: ../../examples/adversarial/images/plot_18_vqgan.py
