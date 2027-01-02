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
least-squares and hinge losses, gradient penalties, two time-scales, spectral
normalization, R1, optimistic steps, relativistic pairs) asked why simultaneous gradient descent
on a min-max problem circles, diverges or collapses onto a few modes, and how
to stop it. The same game also proved useful beyond sampling: to carry a
classifier to a new domain, to learn a readable code (InfoGAN), to imitate
an expert (GAIL) and to learn an encoder (BiGAN). Once training was stable, the architectures grew: conditional
and image-to-image models, progressive growing, self-attention, two
generations of style-based generators, truncation to trade diversity for
quality, augmentation for small datasets, and finally VQGAN, where the adversarial loss became the sharpening term of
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
place of transposed convolutions, which avoids their checkerboard artefacts,
and the domain's own
:class:`~generativeaikit.adversarial.systems.networks.BatchNorm`.

*References:* A. Radford, L. Metz and S. Chintala, "Unsupervised
representation learning with deep convolutional generative adversarial
networks", *ICLR* (2016), `arXiv:1511.06434 <https://arxiv.org/abs/1511.06434>`__.

.. minigallery:: ../../examples/adversarial/images/plot_04_dcgan.py

2015 -- Domain-adversarial training
-----------------------------------

Yaroslav Ganin and Victor Lempitsky used the adversary for something other
than generation. A classifier trained on labelled *source* data fails on a
*target* domain that looks different, and the target has no labels. Their
network has shared features, a label classifier and a domain classifier,
and the features are trained to help the first and defeat the second:

.. math::

   \min_{\theta_f, \theta_y} \max_{\theta_d} \;
   L_y(\theta_f, \theta_y) - \lambda L_d(\theta_f, \theta_d).

The whole game fits in one backward pass thanks to a *gradient reversal
layer*: the identity going forward, multiplication by :math:`-\lambda` going
backward. If the domain classifier is left guessing, the label classifier
sees the same features in both domains. This presumes that the classes are
equally frequent in both; the exercise shows what happens when they are not.

*Implementation:* :func:`generativeaikit.adversarial.systems.domain.grad_reverse` is the layer,
:func:`~generativeaikit.adversarial.systems.domain.reversal_schedule` the paper's rise of :math:`\lambda`, and
:func:`~generativeaikit.adversarial.systems.domain.train_domain_adversarial` adapts a
:class:`~generativeaikit.adversarial.systems.domain.DomainAdversarialNet` from two moons to two rotated moons.
The networks are small perceptrons, trained with Adam at a fixed learning
rate rather than the paper's annealed momentum.

*References:* Y. Ganin, V. Lempitsky, "Unsupervised Domain Adaptation by
Backpropagation", *ICML*, PMLR 37, 1180-1189 (2015), `arXiv:1409.7495 <https://arxiv.org/abs/1409.7495>`__;
Y. Ganin, E. Ustinova, H. Ajakan, P. Germain, H. Larochelle, F. Laviolette,
M. Marchand, V. Lempitsky, "Domain-Adversarial Training of Neural Networks",
*Journal of Machine Learning Research* 17, 1-35 (2016), `arXiv:1505.07818 <https://arxiv.org/abs/1505.07818>`__.

.. minigallery:: ../../examples/adversarial/foundations/plot_20_domain_adversarial.py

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

2016 -- Least-squares GAN
-------------------------

Once the discriminator calls a generated sample real, the cross-entropy
stops pushing it, even if it lies far from the data. Xudong Mao and
co-authors replaced the cross-entropy by a regression onto targets:

.. math::

   \min_D \tfrac12 \mathbb{E}_{p_d}[(D(x) - b)^2] + \tfrac12 \mathbb{E}_{p_g}[(D(x) - a)^2],
   \qquad \min_G \tfrac12 \mathbb{E}_{p_g}[(D(x) - c)^2].

A sample is now pulled until :math:`D(x) = c`, whichever side it starts on.
With :math:`b - c = 1` and :math:`b - a = 2` the game minimizes the Pearson
divergence :math:`\chi^2(p_d + p_g \,\|\, 2 p_g)`. The common choice 0, 1, 1
has the same minimum. CycleGAN trains with this loss.

*Implementation:* ``loss="least_squares"`` in
:func:`generativeaikit.adversarial.systems.losses.discriminator_loss`,
:func:`~generativeaikit.adversarial.systems.losses.generator_loss` and :func:`~generativeaikit.adversarial.systems.gan.train_gan` uses the
targets 0, 1, 1. The example checks the gradients and integrates the
divergence. On the ring of Gaussians both losses cover all eight modes: the
advantage the paper reports for images does not show on a problem this easy.

*References:* X. Mao, Q. Li, H. Xie, R. Y. K. Lau, Z. Wang, S. P. Smolley, "Least
Squares Generative Adversarial Networks", *ICCV*, 2813-2821 (2017),
`arXiv:1611.04076 <https://arxiv.org/abs/1611.04076>`__.

.. minigallery:: ../../examples/adversarial/foundations/plot_19_least_squares_gan.py

2016 -- InfoGAN
---------------

Nothing makes a GAN use its noise in a readable way. Xi Chen and co-authors
split the input into noise :math:`z` and a code :math:`c`, and rewarded the
mutual information between the code and the sample. That quantity needs the
unknown posterior :math:`p(c \mid x)`, so they bound it from below with a
recognition network :math:`Q`, as Barber and Agakov had done in 2003:

.. math::

   L_I = \mathbb{E}[\log Q(c \mid G(z, c))] + H(c) \le I(c; G(z, c)).

On MNIST a ten-valued code came to select the digit, without labels. The
method rewards a code that *can* be read back, not one that means something
to a person; that it often does is a property of the data and the network.

*Implementation:* :func:`generativeaikit.adversarial.systems.infogan.train_infogan` handles one
categorical code, and :func:`~generativeaikit.adversarial.systems.infogan.information_bound` is :math:`L_I`.
:func:`~generativeaikit.adversarial.systems.infogan.code_information` measures what the code says about the
mode of a Gaussian mixture. The paper's continuous codes are left out, and
:math:`Q` is a separate network instead of a second head on the discriminator.

*References:* X. Chen, Y. Duan, R. Houthooft, J. Schulman, I. Sutskever, P. Abbeel,
"InfoGAN: Interpretable Representation Learning by Information Maximizing
Generative Adversarial Nets", *NeurIPS* (2016), `arXiv:1606.03657 <https://arxiv.org/abs/1606.03657>`__;
D. Barber, F. Agakov, "The IM Algorithm: A Variational Approach to
Information Maximization", *NIPS* 16, 201-208 (2003).

.. minigallery:: ../../examples/adversarial/foundations/plot_21_infogan.py

2016 -- Generative adversarial imitation learning
-------------------------------------------------

Jonathan Ho and Stefano Ermon replaced the image by behaviour. An expert shows
what to do, and no reward is given. Copying the expert's action in each state
is supervised learning, and it fails once an error leads to a state that no
demonstration covers. Ho and Ermon compared whole behaviours instead, through
the distribution :math:`\rho_\pi(s, a)` of the state-action pairs that a policy
:math:`\pi` visits:

.. math::

   \min_\pi \max_D \; \mathbb{E}_{\rho_E}[\log D(s, a)]
   + \mathbb{E}_{\rho_\pi}[\log(1 - D(s, a))] - \lambda H(\pi).

Without the entropy term :math:`H` this is the GAN game with the policy as
generator, and its value at the best discriminator is
:math:`2\,\mathrm{JSD}(\rho_E, \rho_\pi) - \log 4`. The discriminator supplies the
missing reward, and any reinforcement learning method can then improve the
policy. The price is that the policy has to act in the environment while it learns.

*Implementation:* :func:`generativeaikit.adversarial.systems.imitation.train_gail` works on a finite
decision process, where :func:`~generativeaikit.adversarial.systems.imitation.occupancy` gives
:math:`\rho_\pi` exactly. :func:`~generativeaikit.adversarial.systems.imitation.behavior_cloning` is the
supervised baseline. The paper trains neural networks on sampled trajectories with
trust-region policy steps; here the discriminator and the action values are
exact, and the entropy term is left out.

*References:* J. Ho, S. Ermon, "Generative Adversarial Imitation Learning",
*NIPS* 29 (2016), `arXiv:1606.03476 <https://arxiv.org/abs/1606.03476>`__.

.. minigallery:: ../../examples/adversarial/foundations/plot_28_gail.py

2016 -- BiGAN and adversarially learned inference
-------------------------------------------------

A GAN turns latents into samples but cannot say which latent a given sample
came from. Two groups found the same answer at nearly the same time: Jeff
Donahue, Philipp Krähenbühl and Trevor Darrell (BiGAN), and Vincent Dumoulin
and co-authors (ALI). Train an encoder :math:`E` in the same game, and show
the discriminator *pairs*:

.. math::

   \min_{G, E} \max_D \; \mathbb{E}_{x}[\log D(x, E(x))]
   + \mathbb{E}_{z}[\log(1 - D(G(z), z))].

At the optimum the two kinds of pair have the same distribution, and for
deterministic maps this forces :math:`E` to invert :math:`G`, although the
loss contains no reconstruction error. In practice the inversion is only
approximate.

*Implementation:* :func:`generativeaikit.adversarial.systems.bigan.train_bigan` trains three small
perceptrons on a curve in the plane with a one-dimensional latent. The
encoder is deterministic, as in BiGAN; ALI's may also be stochastic.

*References:* J. Donahue, P. Krähenbühl, T. Darrell, "Adversarial Feature
Learning", *ICLR* (2017), `arXiv:1605.09782 <https://arxiv.org/abs/1605.09782>`__; V. Dumoulin, I. Belghazi,
B. Poole, O. Mastropietro, A. Lamb, M. Arjovsky, A. Courville, "Adversarially
Learned Inference", *ICLR* (2017), `arXiv:1606.00704 <https://arxiv.org/abs/1606.00704>`__.

.. minigallery:: ../../examples/adversarial/foundations/plot_22_bigan.py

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

2018 -- Optimistic and extragradient training
---------------------------------------------

R1 makes the game converge by changing the loss. The alternative is to
change the update. Near the solution of a min-max problem the update field
:math:`v` rotates, and a plain step follows the tangent outwards. Looking one
step ahead turns it inwards. Korpelevich's *extragradient* method of 1976
evaluates the field at a trial point; the *optimistic* rule, which
Constantinos Daskalakis and co-authors brought to GANs, extrapolates from the
previous evaluation and so needs only one per step:

.. math::

   u_{t+1} = u_t + h \, v(u_t + h \, v(u_t)), \qquad
   u_{t+1} = u_t + 2h \, v(u_t) - h \, v(u_{t-1}).

On :math:`\min_x \max_y xy` plain simultaneous steps spiral outwards for
every :math:`h`, while both rules converge for small :math:`h`. Gauthier Gidel
and co-authors placed them in the theory of variational inequalities and
showed how extragradient can reuse a past gradient.

*Implementation:* ``method="extragradient"`` and ``method="optimistic"`` in
:func:`generativeaikit.adversarial.systems.games.quadratic_game` and
:func:`~generativeaikit.adversarial.systems.games.dirac_gan`. The example checks both rates against their closed
forms. Only these two-parameter games are covered: the optimistic and
extragradient versions of Adam that the papers use on images are not
implemented.

*References:* G. M. Korpelevich, "The extragradient method for finding saddle
points and other problems", *Ekonomika i Matematicheskie Metody* 12, 747-756
(1976); C. Daskalakis, A. Ilyas, V. Syrgkanis, H. Zeng, "Training GANs with
Optimism", *ICLR* (2018), `arXiv:1711.00141 <https://arxiv.org/abs/1711.00141>`__; G. Gidel, H. Berard,
G. Vignoud, P. Vincent, S. Lacoste-Julien, "A Variational Inequality
Perspective on Generative Adversarial Networks", *ICLR* (2019),
`arXiv:1802.10551 <https://arxiv.org/abs/1802.10551>`__.

.. minigallery:: ../../examples/adversarial/dynamics/plot_24_optimistic_extragradient.py

2018 -- Hinge loss, projection discriminator and self-attention
---------------------------------------------------------------

Three parts that large conditional GANs, BigGAN among them, were then built
from. The *hinge loss*, from Jae Hyun Lim and Jong Chul Ye's Geometric GAN,
stops training the discriminator on samples it already classifies with a
margin:

.. math::

   L_D = \mathbb{E}_{p_d}[\max(0, 1 - D(x))] + \mathbb{E}_{p_g}[\max(0, 1 + D(x))],
   \qquad L_G = -\mathbb{E}_{p_g}[D(x)].

The *projection discriminator* of Takeru Miyato and Masanori Koyama lets the
label in through an inner product,
:math:`f(x, y) = v_y^\top \phi(x) + \psi(\phi(x))`, the form that the optimal
logit takes for many class-conditional densities. And the *self-attention GAN*
of Han Zhang, Ian Goodfellow, Dimitris Metaxas and Augustus Odena lets every
position of an image look at every other one,

.. math::

   o_i = \sum_j \mathrm{softmax}_j(q_i^\top k_j) \, v_j, \qquad y_i = \gamma o_i + x_i,

so that distant parts can agree. The weight :math:`\gamma` starts at 0: the
network first learns local structure.

*Implementation:* :class:`generativeaikit.adversarial.systems.projection.ProjectionDiscriminator`
takes the label as :func:`~generativeaikit.adversarial.systems.gan.train_gan` passes it, and
:class:`~generativeaikit.adversarial.systems.projection.SelfAttention2d` is the attention block; the hinge loss
is in :func:`~generativeaikit.adversarial.systems.losses.discriminator_loss`. The example derives the projection
form for Gaussian classes and trains a discriminator on a task that needs two
opposite corners compared. It does not train a full self-attention GAN, and it
omits the final 1x1 convolution of the paper's attention block.

*References:* J. H. Lim, J. C. Ye, "Geometric GAN" (2017), `arXiv:1705.02894 <https://arxiv.org/abs/1705.02894>`__;
T. Miyato, M. Koyama, "cGANs with Projection Discriminator", *ICLR* (2018),
`arXiv:1802.05637 <https://arxiv.org/abs/1802.05637>`__; H. Zhang, I. Goodfellow, D. Metaxas, A. Odena,
"Self-Attention Generative Adversarial Networks", *ICML*, PMLR 97, 7354-7363
(2019), `arXiv:1805.08318 <https://arxiv.org/abs/1805.08318>`__.

.. minigallery:: ../../examples/adversarial/images/plot_23_projection_self_attention.py

2018 -- Relativistic GANs, and R3GAN
------------------------------------

A discriminator that sees better fakes should also trust the real samples less,
yet the usual generator loss never touches them. Alexia Jolicoeur-Martineau
made the judgement relative: the critic :math:`C` rates how much more realistic
a real sample is than a generated one,

.. math::

   L_D = \mathbb{E}\big[\mathrm{softplus}(C(G(z)) - C(x))\big], \qquad
   L_G = \mathbb{E}\big[\mathrm{softplus}(C(x) - C(G(z)))\big].

Ruoyu Sun and co-authors showed in 2020 why pairing can help. For a class of
ordinary GAN losses the landscape has exponentially many bad basins, each a form
of mode collapse, and the paired loss has none. A good landscape does not make the
dynamics converge, however: on the Dirac-GAN the relativistic game still
circles. In 2024 Yiwen Huang, Aaron Gokaslan, Volodymyr Kuleshov and James Tompkin
added zero-centred gradient penalties on both real (R1) and generated (R2)
samples and proved local convergence. With a modern convolutional network this
plain recipe, R3GAN, surpassed StyleGAN2 without its collection of tricks.

*Implementation:* ``loss="relativistic"`` in
:func:`generativeaikit.adversarial.systems.gan.train_gan`, with the weights ``r1`` and ``r2`` of the
two penalties. The example checks that the best critic is
:math:`\log p/q` up to a constant and that the penalties stop the circling. On the
small Gaussian mixtures used here the relativistic loss trains as well as the
others, not better, and the R3GAN network is not built.

*References:* A. Jolicoeur-Martineau, "The relativistic discriminator: a key
element missing from standard GAN", *ICLR* (2019), `arXiv:1807.00734 <https://arxiv.org/abs/1807.00734>`__;
R. Sun, T. Fang, A. Schwing, "Towards a Better Global Loss Landscape of GANs",
*NeurIPS* (2020), `arXiv:2011.04926 <https://arxiv.org/abs/2011.04926>`__; Y. Huang, A. Gokaslan,
V. Kuleshov, J. Tompkin, "The GAN is dead; long live the GAN! A Modern GAN
Baseline", *NeurIPS* 37 (2024), `arXiv:2501.05441 <https://arxiv.org/abs/2501.05441>`__.

.. minigallery:: ../../examples/adversarial/dynamics/plot_27_relativistic_gan.py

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

2019 -- StyleGAN2
-----------------

StyleGAN's images had blob-shaped artefacts. Tero Karras and co-authors
traced them to the instance normalization in AdaIN. It divides each map by
its actual standard deviation, and the generator had learned to get around it
by painting one strong spike that dominates the statistics. StyleGAN2 moves
the style into the convolution weights and normalizes by the *expected*
standard deviation, which no spike can influence:

.. math::

   w'_{ijk} = s_i w_{ijk}, \qquad
   w''_{ijk} = \frac{w'_{ijk}}{\sqrt{\sum_{i,k} w'^2_{ijk} + \epsilon}}.

*Path-length regularization* was the second change. It asks that a step in
the latent :math:`w` change the image by the same amount everywhere and in
every direction,

.. math::

   \mathbb{E}_{w, y} \left( \| J_w^\top y \| - a \right)^2, \qquad
   J_w = \frac{\partial g}{\partial w}, \quad y \sim N(0, I),

with :math:`a` the running mean of the lengths. This made the generator
smoother and easier to invert.

*Implementation:* :func:`generativeaikit.adversarial.systems.stylegan2.modulated_conv2d`,
:class:`~generativeaikit.adversarial.systems.stylegan2.StyleGenerator2` for images up to 16x16, and
:func:`~generativeaikit.adversarial.systems.stylegan2.path_length_penalty`. The engine has no second
derivatives, so the penalty takes one directional derivative by a central
difference. The example minimizes the penalty alone on an untrained
generator, where the relative spread of the lengths falls by about a fifth;
no full StyleGAN2 is trained. Skip connections, noise inputs and lazy
regularization are left out.

*References:* T. Karras, S. Laine, M. Aittala, J. Hellsten, J. Lehtinen, T. Aila,
"Analyzing and Improving the Image Quality of StyleGAN", *CVPR*, 8107-8116
(2020), `arXiv:1912.04958 <https://arxiv.org/abs/1912.04958>`__.

.. minigallery:: ../../examples/adversarial/images/plot_25_stylegan2.py

2020 -- Augmentation for small datasets: DiffAugment and ADA
------------------------------------------------------------

With few images the discriminator memorizes them, and its feedback stops
meaning anything. Augmenting the real images alone teaches the generator to
produce augmented images. In June 2020 two groups published the same remedy:
augment everything the discriminator sees, real and generated, in both
players' steps, and let the generator's gradient pass through the
augmentation :math:`T`,

.. math::

   L_D = \mathbb{E}_{p_d}[f_D(-D(T(x)))] + \mathbb{E}_z[f_D(D(T(G(z))))], \qquad
   L_G = \mathbb{E}_z[f_G(-D(T(G(z))))].

Shengyu Zhao and co-authors (DiffAugment) fix the augmentation. Tero Karras
and co-authors (ADA) apply it with a probability :math:`p` that rises when the
discriminator grows too sure of the real images. They also explained when it
cannot leak into the samples: when its effect on the *distribution* of images
can be undone, which holds for random quarter turns whenever :math:`p < 1`.

*Implementation:* :func:`generativeaikit.adversarial.systems.augmentation.diff_augment` has
brightness, translation and cutout (not saturation and contrast),
:class:`~generativeaikit.adversarial.systems.augmentation.AdaptiveAugment` is ADA's controller with these three
operations instead of the paper's pipeline of eighteen, and either can be the
``augment`` argument of :func:`~generativeaikit.adversarial.systems.gan.train_gan`.
:func:`~generativeaikit.adversarial.systems.augmentation.rotation_mixing` is the matrix behind the leak
argument. The example measures the discriminator's memorization of 24 images;
at this size we saw no improvement of the generated samples themselves.

*References:* S. Zhao, Z. Liu, J. Lin, J.-Y. Zhu, S. Han, "Differentiable
Augmentation for Data-Efficient GAN Training", *NeurIPS* (2020),
`arXiv:2006.10738 <https://arxiv.org/abs/2006.10738>`__; T. Karras, M. Aittala, J. Hellsten, S. Laine, J. Lehtinen,
T. Aila, "Training Generative Adversarial Networks with Limited Data",
*NeurIPS* (2020), `arXiv:2006.06676 <https://arxiv.org/abs/2006.06676>`__.

.. minigallery:: ../../examples/adversarial/images/plot_26_differentiable_augmentation.py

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
