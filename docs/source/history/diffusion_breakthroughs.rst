Diffusion models: breakthroughs
===============================

.. include:: /_generated/nav/diffusion.rst

.. epigraph::

   "Creating noise from data is easy; creating data from noise is generative modeling."
   -- Yang Song et al., *Score-based generative modeling through stochastic
   differential equations*, 2021

A diffusion model destroys data with noise, step by step, until nothing but a Gaussian is
left, and learns to run the destruction backwards. The mathematics was in place long before
the models: Robbins (1956) showed that the distribution of the noisy data is enough to
denoise it, Anderson (1982) that a diffusion has a reverse-time diffusion whose drift needs
only the *score* :math:`\nabla_x \log p_t(x)`, and Hyvärinen (2005) and Vincent (2011) how to
fit a score from samples without ever normalizing a density. Sohl-
Dickstein's 2015 paper put the pieces together as a latent-variable model with a
variational bound; Song and Ermon's noise-conditional networks (2019) and Ho's DDPM (2020)
made it work on images. What followed split three ways. *Faster sampling*: deterministic
DDIM steps, the probability flow ODE, EDM's second-order solver and Karras noise levels, the
exponential integrators of DPM-Solver, then distillation, consistency models and distribution
matching down to one or two network calls. *Control*: classifier guidance, then
classifier-free guidance, the trick behind text-to-image models, editing and inverse problems
with a pretrained model, and ControlNet's added conditions.
*Scale and new data*: latent diffusion moved the work to an autoencoder's latent space,
diffusion transformers replaced the U-Net, and discrete and latent-space diffusion reached
text, first as D3PM, then as masked and score-entropy diffusion (SEDD, MDLM), large masked
language models (LLaDA) and continuous latent diffusion language models (Cola DLM).

This chronology traces the ideas behind :mod:`generativeaikit.diffusion`. The theory runs on a ring
of eight 2D Gaussians, a :class:`~generativeaikit.diffusion.core.base.GaussianMixture` whose noised
density, score and denoiser are exact at every noise level, so every learned network and
every sampler is compared with the truth: sample quality is a kernel MMD to fresh data and
mode coverage is counted exactly. The image entries use 16x16 synthetic shapes and the text
entries balanced bracket (Dyck) strings, with bundled checkpoints for anything that trains
for more than a few seconds. Langevin's equation itself belongs to physicskit; here it is
only a sampler.

.. contents:: Timeline
   :local:
   :depth: 1

1956 -- Denoising from the score (Tweedie's formula)
----------------------------------------------------

Herbert Robbins asked how to estimate many unknown means, each seen once through noise, when
their prior is unknown too. His answer was that the prior is not needed: the distribution of
the *noisy* data is enough. For Poisson counts the best estimate is
:math:`(k+1)\,p(k+1)/p(k)`, which can be read off the histogram. For Gaussian noise the
formula, which Robbins credited to Maurice Tweedie, uses the score of the noisy density. With
:math:`x = \alpha x_0 + \sigma\varepsilon`,

.. math::

   \mathbb E[x_0 \mid x] = \frac{x + \sigma^2\,\nabla_x \log p(x)}{\alpha} .

Denoising and knowing the score are therefore the same thing. This identity is what lets a
diffusion model predict the noise, the clean data or the score interchangeably.

*Implementation:* :func:`~generativeaikit.diffusion.systems.denoising.robbins_estimate` and
:func:`~generativeaikit.diffusion.systems.denoising.tweedie`. On 20,000 Poisson counts Robbins' estimate has a mean squared error of
1.07, against 2.03 for the counts themselves and 1.01 for the exact posterior mean. On
Gaussian data, a score fitted to noisy values only denoises them to an error of 0.38, from
1.00, where the exact score gives 0.35. The smoothing of the histogram that later empirical
Bayes work added is left out.

*References:* H. Robbins, "An empirical Bayes approach to statistics", *Proceedings of the
Third Berkeley Symposium on Mathematical Statistics and Probability* 1, 157-163 (1956).
B. Efron, "Tweedie's formula and selection bias", *Journal of the American Statistical
Association* 106(496), 1602-1614 (2011),
`DOI <https://doi.org/10.1198/jasa.2011.tm11181>`__.

.. minigallery:: ../../examples/diffusion/score/plot_20_tweedie.py

1982 -- Reverse-time diffusion
------------------------------

Brian Anderson showed that a diffusion :math:`dx = f(x, t)\,dt + g(t)\,dw` run from the
data to noise has a reverse-time counterpart, again a diffusion, that runs from noise back
to the data and has the same marginals :math:`p_t` at every time:

.. math::

   dx = \big[f(x, t) - g(t)^2\,\nabla_x \log p_t(x)\big]\,dt + g(t)\,d\bar w .

The only unknown is the score of the noised marginals. Every diffusion model since is a way
of estimating that score and integrating this equation, or the deterministic flow that
shares its marginals.

*Implementation:* :func:`generativeaikit.diffusion.systems.sde.reverse_sde_sample` integrates the
reverse SDE by Euler-Maruyama for a :class:`~generativeaikit.diffusion.core.base.VPSDE` or
:class:`~generativeaikit.diffusion.core.base.VESDE`, with the ring's exact score from
:func:`~generativeaikit.diffusion.systems.sde.mixture_score`. The example checks that dropping the
score term leaves the forward drift run backwards, which does not recover the data.
Anderson's paper is about filtering and smoothing, not generation.

*References:* B. D. O. Anderson, "Reverse-time diffusion equation models", *Stochastic
Processes and their Applications* 12(3), 313-326 (1982),
`DOI <https://doi.org/10.1016/0304-4149(82)90051-5>`__.

.. minigallery:: ../../examples/diffusion/score/plot_01_anderson.py

2005 -- Score matching
----------------------

Aapo Hyvärinen fitted unnormalized models by matching the model's score
:math:`s_\theta = \nabla_x \log \tilde p_\theta` to the data's. Integration by parts removes
the unknown data score from the Fisher divergence:

.. math::

   J(\theta) = \mathbb E_{p}\Big[\tfrac12 \|s_\theta(x)\|^2
   + \operatorname{tr} \nabla_x s_\theta(x)\Big] + \text{const}.

The partition function never appears, because the score of :math:`\tilde p_\theta / Z` does
not depend on :math:`Z`. For an exponential family with sufficient statistics
:math:`T(x)` the objective is quadratic in the parameters and has a closed-form minimizer.

*Implementation:* :func:`generativeaikit.diffusion.systems.score_matching.ism_fit` solves implicit
score matching in closed form for a polynomial log-density built from
:func:`~generativeaikit.diffusion.systems.score_matching.monomials`. On Gaussian data the degree-two
fit equals maximum likelihood; on a bimodal density higher degrees lower the Fisher
divergence. The trace term needs second derivatives, which is why it does not scale to
neural networks and images.

*References:* A. Hyvärinen, "Estimation of non-normalized statistical models by score
matching", *Journal of Machine Learning Research* 6, 695-709 (2005),
`JMLR <https://jmlr.org/papers/v6/hyvarinen05a.html>`__.

.. minigallery:: ../../examples/diffusion/score/plot_02_hyvarinen.py

2011 -- Denoising score matching
--------------------------------

Pascal Vincent showed that the score of a *noised* density can be learned without any
derivatives of the model. Corrupt each sample, :math:`\tilde x = x + \sigma \varepsilon`,
and regress onto the score of the corruption kernel:

.. math::

   \mathbb E_{x, \varepsilon}\Big\|s_\theta(\tilde x)
   + \frac{\tilde x - x}{\sigma^2}\Big\|^2,

whose minimizer is :math:`\nabla \log q_\sigma`, the score of the data convolved with
:math:`N(0, \sigma^2 I)`. The paper read this as the theory behind denoising autoencoders;
it became the training loss of every diffusion model.

*Implementation:* :func:`generativeaikit.diffusion.systems.score_matching.dsm_fit` solves the
polynomial case by least squares, and
:func:`~generativeaikit.diffusion.systems.score_matching.dsm_loss` trains a
:class:`~generativeaikit.diffusion.systems.networks.ScoreMLP`. The example compares the learned score
with the exact smoothed score of the mixture, whose relative error is under 15%.

*References:* P. Vincent, "A connection between score matching and denoising
autoencoders", *Neural Computation* 23(7), 1661-1674 (2011),
`DOI <https://doi.org/10.1162/NECO_a_00142>`__.

.. minigallery:: ../../examples/diffusion/score/plot_03_vincent.py

2015 -- Diffusion probabilistic models
--------------------------------------

Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan and Surya Ganguli, borrowing from
non-equilibrium thermodynamics, defined a generative model as the reverse of a fixed
Markov chain that turns data into Gaussian noise. With small steps every reverse kernel is
close to Gaussian, and the model's negative log-likelihood is bounded by a sum of
per-step KL divergences:

.. math::

   -\log p_\theta(x_0) \le \mathbb E_q\Big[\mathrm{KL}(q(x_T \mid x_0) \,\|\, p(x_T))
   + \sum_{t > 1} \mathrm{KL}(q(x_{t-1} \mid x_t, x_0) \,\|\, p_\theta(x_{t-1} \mid x_t))
   - \log p_\theta(x_0 \mid x_1)\Big].

The bound tightens as the number of steps grows, the reason diffusion models take hundreds
of them.

*Implementation:* :func:`generativeaikit.diffusion.systems.bound.variational_bound` evaluates the
bound term by term with the exact posterior mean of the mixture instead of a trained
network, returning a :class:`~generativeaikit.diffusion.core.base.VariationalBound`. For Gaussian
data it is tight to within 0.02 nats with the true reverse variance; on the ring it falls
towards the true NLL as :math:`T` grows.

*References:* J. Sohl-Dickstein, E. A. Weiss, N. Maheswaranathan and S. Ganguli, "Deep
unsupervised learning using nonequilibrium thermodynamics", *ICML* (2015),
`arXiv:1503.03585 <https://arxiv.org/abs/1503.03585>`__.

.. minigallery:: ../../examples/diffusion/sampling/plot_04_sohl_dickstein.py

2019 -- Noise-conditional score networks and annealed Langevin
--------------------------------------------------------------

Langevin dynamics, :math:`x \leftarrow x + \tfrac{\epsilon}{2} \nabla \log p(x) +
\sqrt\epsilon\, z`, samples from :math:`p` given only its score. Yang Song and Stefano Ermon
saw two reasons it fails on real data: the score is unreliable where there is no data, and
the chain mixes between separated modes so slowly that their weights come out wrong. They
trained one network on many noise levels :math:`\sigma_1 > \dots > \sigma_L`,

.. math::

   \mathcal L = \sum_i \sigma_i^2\, \mathbb E\Big\|s_\theta(\tilde x, \sigma_i)
   + \frac{\tilde x - x}{\sigma_i^2}\Big\|^2,

and annealed: Langevin at the largest :math:`\sigma` first, each level warm-starting the
next. Large noise connects the modes; small noise sharpens them. Langevin's equation as a
model of Brownian motion is taught in
`physicskit <https://cpoli.github.io/physicskit/history/statphys_breakthroughs.html#the-langevin-equation>`__.

*Implementation:* :func:`generativeaikit.diffusion.systems.langevin.langevin_sample` and
:func:`~generativeaikit.diffusion.systems.langevin.annealed_langevin` take any score function, and
:func:`~generativeaikit.diffusion.systems.score_matching.ncsn_sigmas` gives the geometric levels. A
:class:`~generativeaikit.diffusion.systems.networks.ScoreMLP` on ten levels replaces the paper's
RefineNet. Even with the exact score, single-level Langevin from a skewed start keeps the
wrong mode weights; the annealed learned sampler covers every mode to within 0.04.

*References:* Y. Song and S. Ermon, "Generative modeling by estimating gradients of the
data distribution", *NeurIPS* (2019),
`arXiv:1907.05600 <https://arxiv.org/abs/1907.05600>`__.

.. minigallery:: ../../examples/diffusion/score/plot_05_ncsn.py

2020 -- Denoising diffusion probabilistic models
------------------------------------------------

Jonathan Ho, Ajay Jain and Pieter Abbeel made the 2015 model work on images. They used a
fixed variance schedule :math:`\beta_t` with
:math:`x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \varepsilon`, and
parameterized the reverse mean through a noise predictor. Dropping the bound's weights
gives a plain regression:

.. math::

   \mathcal L_{\text{simple}} = \mathbb E_{t, x_0, \varepsilon}
   \big\|\varepsilon - \varepsilon_\theta(x_t, t)\big\|^2 .

That loss is denoising score matching over all noise levels at once, since
:math:`\varepsilon_\theta = -\sqrt{1 - \bar\alpha_t}\, s_\theta`. Sampling is ancestral, one
network call for each of the :math:`T = 1000` steps.

*Implementation:* :func:`generativeaikit.diffusion.systems.ddpm.ddpm_loss` and
:func:`~generativeaikit.diffusion.systems.ddpm.ddpm_sample`, with schedules from
:mod:`generativeaikit.diffusion.systems.schedules`. A 69k-parameter
:class:`~generativeaikit.diffusion.systems.networks.ScoreMLP` replaces the U-Net. It is compared with
the ring's exact :math:`\varepsilon^*` from
:func:`~generativeaikit.diffusion.systems.schedules.mixture_eps`, and 200 steps replace 1000.

*References:* J. Ho, A. Jain and P. Abbeel, "Denoising diffusion probabilistic models",
*NeurIPS* (2020), `arXiv:2006.11239 <https://arxiv.org/abs/2006.11239>`__.

.. minigallery:: ../../examples/diffusion/sampling/plot_06_ddpm.py

2020 -- Denoising diffusion implicit models
-------------------------------------------

Jiaming Song, Chenlin Meng and Stefano Ermon noticed that the DDPM loss depends only on the
marginals :math:`q(x_t \mid x_0)`, so a whole family of non-Markovian forward processes
shares the same trained network. Their reverse step is

.. math::

   x_{t-1} = \sqrt{\bar\alpha_{t-1}}\,\hat x_0
   + \sqrt{1 - \bar\alpha_{t-1} - \sigma_t^2}\,\varepsilon_\theta(x_t, t) + \sigma_t z,

with :math:`\sigma_t = 0` giving a deterministic sampler. It takes large steps along a
subsequence of times, and run forwards it inverts an image to its latent noise.

*Implementation:* :func:`generativeaikit.diffusion.systems.ddim.ddim_sample` with
:func:`~generativeaikit.diffusion.systems.ddim.ddim_sigma` for the ``eta`` family,
:func:`~generativeaikit.diffusion.systems.schedules.respace` for the subsequence, and
:func:`~generativeaikit.diffusion.systems.ddim.ddim_invert`. The noise predictor is the exact
:math:`\varepsilon^*`. With it, DDIM and DDPM both reach an MMD under 0.01 at 10 steps (the
paper's large DDIM advantage comes from network error). The inversion round-trip error
halves each time the number of steps doubles.

*References:* J. Song, C. Meng and S. Ermon, "Denoising diffusion implicit models", *ICLR*
(2021), `arXiv:2010.02502 <https://arxiv.org/abs/2010.02502>`__.

.. minigallery:: ../../examples/diffusion/sampling/plot_07_ddim.py

2021 -- Score-based generative modeling through SDEs
----------------------------------------------------

Yang Song, Jascha Sohl-Dickstein, Diederik Kingma, Abhishek Kumar, Stefano Ermon and Ben
Poole unified NCSN and DDPM as discretizations of two SDEs, the variance-exploding and the
variance-preserving, and reversed them with Anderson's equation. They also found a
deterministic *probability flow* ODE with the same marginals,

.. math::

   \frac{dx}{dt} = f(x, t) - \tfrac12 g(t)^2\, \nabla_x \log p_t(x),

which turns a diffusion model into a continuous normalizing flow with exact
log-likelihoods. By the instantaneous change of variables,
:math:`\frac{d}{dt}\log p_t(x(t)) = -\nabla \cdot \big(\tfrac{dx}{dt}\big)`.

*Implementation:* :func:`generativeaikit.diffusion.systems.sde.reverse_sde_sample`,
:func:`~generativeaikit.diffusion.systems.sde.probability_flow_sample` and
:func:`~generativeaikit.diffusion.systems.sde.ode_log_likelihood`, with an exact divergence from the
mixture or the finite-difference default
:func:`~generativeaikit.diffusion.systems.sde.fd_divergence` (in place of the paper's Hutchinson
estimator). Both likelihoods are within 0.003 nats of the ring's true log-density.

*References:* Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon and B. Poole,
"Score-based generative modeling through stochastic differential equations", *ICLR*
(2021), `arXiv:2011.13456 <https://arxiv.org/abs/2011.13456>`__.

.. minigallery:: ../../examples/diffusion/sampling/plot_08_score_sde.py

2021 -- Improved DDPM
---------------------

Alex Nichol and Prafulla Dhariwal fixed two weaknesses of DDPM's likelihood. The linear
schedule wastes its last steps on almost pure noise, so they proposed a cosine schedule,
:math:`\bar\alpha_t = \cos^2\!\big(\tfrac{t/T + s}{1 + s}\cdot\tfrac\pi2\big)`. DDPM also
fixed the reverse variance to :math:`\beta_t` or :math:`\tilde\beta_t`, which matters when
there are few steps, so they learned an interpolation between the two:

.. math::

   \Sigma_\theta(x_t, t) = \exp\big(v \log \beta_t + (1 - v) \log \tilde\beta_t\big).

*Implementation:* :func:`generativeaikit.diffusion.systems.schedules.cosine_schedule` and
:func:`~generativeaikit.diffusion.systems.schedules.snr`, plus
:func:`~generativeaikit.diffusion.systems.improved.interpolated_variance`. On Gaussian data the true
reverse variance is known
(:func:`~generativeaikit.diffusion.systems.improved.gaussian_reverse_variance`), so the learned
:math:`v` is replaced by the exact optimum
:func:`~generativeaikit.diffusion.systems.improved.optimal_interpolation`. It gives the lowest bound
at every number of steps. Under the linear schedule 17% of steps have an SNR below
:math:`10^{-3}`; under the cosine schedule 2% do.

*References:* A. Nichol and P. Dhariwal, "Improved denoising diffusion probabilistic
models", *ICML* (2021), `arXiv:2102.09672 <https://arxiv.org/abs/2102.09672>`__.

.. minigallery:: ../../examples/diffusion/sampling/plot_09_improved.py

2021 -- Classifier guidance
---------------------------

Prafulla Dhariwal and Alex Nichol showed that diffusion beats GANs on ImageNet, partly by
steering the sampler with a classifier trained on noisy images. By Bayes' rule the
conditional score is the unconditional score plus a classifier gradient, and they scaled
that gradient:

.. math::

   \hat\varepsilon(x_t) = \varepsilon_\theta(x_t)
   - s \sqrt{1 - \bar\alpha_t}\; \nabla_{x_t} \log p_\phi(y \mid x_t).

A scale :math:`s > 1` trades diversity for samples that look more like the class.

*Implementation:* :func:`generativeaikit.diffusion.systems.guidance.classifier_guided_eps`, with the
ring's exact noisy-classifier gradient
:func:`~generativeaikit.diffusion.systems.guidance.exact_classifier_grad` in place of a trained
classifier (:func:`~generativeaikit.diffusion.systems.guidance.classifier_loss` and
:func:`~generativeaikit.diffusion.systems.guidance.classifier_grad` train one). Asking for one mode,
the fraction of samples landing in it rises from 0.12 unguided to 0.99 at :math:`s = 1`.

*References:* P. Dhariwal and A. Nichol, "Diffusion models beat GANs on image synthesis",
*NeurIPS* (2021), `arXiv:2105.05233 <https://arxiv.org/abs/2105.05233>`__.

.. minigallery:: ../../examples/diffusion/guidance/plot_10_classifier_guidance.py

2021 -- Discrete diffusion (D3PM)
---------------------------------

Jacob Austin, Daniel Johnson, Jonathan Ho, Daniel Tarlow and Rianne van den Berg defined
diffusion on categorical data through transition matrices. A one-hot token evolves as

.. math::

   q(x_t \mid x_0) = \operatorname{Cat}(x_t;\ x_0 \bar Q_t), \qquad
   \bar Q_t = Q_1 \cdots Q_t,

with a uniform, Gaussian-like or *absorbing* (mask) :math:`Q_t`. A network predicts
:math:`p_\theta(x_0 \mid x_t)`, and the reverse step marginalizes the exact posterior over
it. The absorbing process links diffusion to BERT-style masked language modelling, and it
is where diffusion language models start.

*Implementation:* :func:`generativeaikit.diffusion.systems.d3pm.uniform_process`,
:func:`~generativeaikit.diffusion.systems.d3pm.absorbing_process`,
:func:`~generativeaikit.diffusion.systems.d3pm.d3pm_loss` (the hybrid loss) and
:func:`~generativeaikit.diffusion.systems.d3pm.d3pm_sample`. A 19k-parameter
:class:`~generativeaikit.diffusion.systems.networks.TokenDenoiser` from the ``d3pm`` checkpoint takes
20 steps on Dyck strings, not text. About 43% of its samples are balanced, against none
from a per-position factorized baseline.

*References:* J. Austin, D. D. Johnson, J. Ho, D. Tarlow and R. van den Berg, "Structured
denoising diffusion models in discrete state-spaces", *NeurIPS* (2021),
`arXiv:2107.03006 <https://arxiv.org/abs/2107.03006>`__.

.. minigallery:: ../../examples/diffusion/text/plot_11_d3pm.py

2021 -- Variational diffusion models
------------------------------------

Diederik Kingma, Tim Salimans, Ben Poole and Jonathan Ho wrote the variational bound in terms
of the signal-to-noise ratio :math:`\mathrm{SNR}(t) = \alpha_t^2/\sigma_t^2`. With infinitely
many steps the diffusion loss is one integral:

.. math::

   \mathcal L_\infty(x_0) = -\tfrac12 \int_0^1 \mathrm{SNR}'(t)\;
   \mathbb E\,\big\|x_0 - \hat x_0(z_t; t)\big\|^2\, dt .

A change of variables from :math:`t` to the SNR removes the schedule, so the bound depends
only on the SNR at the two ends. The schedule still sets the variance of the estimate, so it
can be learned to reduce it. The paper reached state-of-the-art likelihoods on images and
explained how the many weighted losses in use relate to one bound.

*Implementation:* :func:`~generativeaikit.diffusion.systems.vdm.vdm_loss`, :func:`~generativeaikit.diffusion.systems.vdm.vdm_bound` and
:func:`~generativeaikit.diffusion.systems.vdm.low_variance_gamma`. With the ring's exact denoiser the bound falls from 4.87 nats at 30
steps to 1.76 at 1000 and 1.73 in continuous time, where the exact negative log-likelihood is
1.70. Three schedules give the same loss within the Monte Carlo error, and the fitted one
halves its variance. The schedule is fitted from binned errors instead of a monotone network,
and the Fourier features of the paper are left out.

*References:* D. P. Kingma, T. Salimans, B. Poole and J. Ho, "Variational diffusion models",
*NeurIPS* (2021), `arXiv:2107.00630 <https://arxiv.org/abs/2107.00630>`__.

.. minigallery:: ../../examples/diffusion/sampling/plot_23_vdm.py

2022 -- Latent diffusion models
-------------------------------

Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser and Björn Ommer split image
generation in two. An autoencoder, trained once, compresses images to a latent grid that
keeps their perceptual content; diffusion runs on the latents:

.. math::

   \mathcal L_{\text{LDM}} = \mathbb E_{\mathcal E(x), \varepsilon, t}
   \big\|\varepsilon - \varepsilon_\theta(z_t, t, \tau(y))\big\|^2 .

The expensive network sees far fewer dimensions, and cross-attention to a text encoder
:math:`\tau(y)` made the model the basis of Stable Diffusion.

*Implementation:* the ``ldm`` checkpoint holds a
:class:`~generativeaikit.diffusion.systems.networks.ConvAutoencoder` mapping 16x16x3 shapes to a
4x4x4 latent (12 times fewer numbers) and a
:class:`~generativeaikit.diffusion.systems.networks.ScoreMLP` prior on the normalized latents. There
is no perceptual or adversarial loss and no text conditioning. Sixteen samples take about
0.01 s, against 0.9 s for the pixel-space U-Net.

*References:* R. Rombach, A. Blattmann, D. Lorenz, P. Esser and B. Ommer, "High-resolution
image synthesis with latent diffusion models", *CVPR* (2022),
`arXiv:2112.10752 <https://arxiv.org/abs/2112.10752>`__.

.. minigallery:: ../../examples/diffusion/images/plot_12_ldm.py

2022 -- Classifier-free guidance
--------------------------------

Jonathan Ho and Tim Salimans removed the classifier. One network is trained both with and
without the condition, by dropping the label with some probability, and sampling
extrapolates from the unconditional prediction towards the conditional one:

.. math::

   \hat\varepsilon = (1 + w)\, \varepsilon_\theta(x_t, y) - w\, \varepsilon_\theta(x_t, \varnothing).

The implicit classifier :math:`p(y \mid x_t) \propto p(x_t \mid y) / p(x_t)` is raised to
the power :math:`w`. Every text-to-image model since guides this way.

*Implementation:* :func:`generativeaikit.diffusion.systems.guidance.cfg_eps`, with
:func:`~generativeaikit.diffusion.systems.ddpm.ddpm_loss`'s ``p_uncond`` and ``null_class`` for
label dropout. A 70k-parameter :class:`~generativeaikit.diffusion.systems.networks.ScoreMLP` trained
in the example concentrates one ring mode as :math:`w` grows. The ``ddpm_shapes`` U-Net
checkpoint shows the same narrowing on images.

*References:* J. Ho and T. Salimans, "Classifier-free diffusion guidance", *NeurIPS
Workshop on Deep Generative Models* (2021, arXiv 2022),
`arXiv:2207.12598 <https://arxiv.org/abs/2207.12598>`__.

.. minigallery:: ../../examples/diffusion/guidance/plot_13_cfg.py

2022 -- Editing and inverse problems
------------------------------------

A model trained only to generate can also edit, fill in and reconstruct, without any further
training. SDEdit (Chenlin Meng and co-authors, 2021) adds noise to a rough guide and denoises
it: the starting level trades faithfulness for realism. RePaint (Andreas Lugmayr and
co-authors) fills in missing pixels by overwriting the known ones, suitably noised, at every
step, and goes back and forth to make the two parts agree. Diffusion posterior sampling
(Hyungjin Chung and co-authors) handles any measurement :math:`y = A x_0 + n` by correcting
each step with the gradient of the misfit of the denoised estimate:

.. math::

   x_{t-1} \leftarrow x_{t-1} - \zeta\, \nabla_{x_t} \big\|y - A\,\hat x_0(x_t)\big\| .

The pretrained model acts as a prior, and only the measurement changes from task to task.

*Implementation:* :func:`~generativeaikit.diffusion.systems.inverse.sdedit`, :func:`~generativeaikit.diffusion.systems.inverse.repaint_sample` and
:func:`~generativeaikit.diffusion.systems.inverse.dps_sample`, compared with the exact posterior of
:func:`~generativeaikit.diffusion.systems.inverse.linear_posterior`. Given one coordinate of a point on the ring, two modes are
possible. RePaint puts 85% of its samples near a mode in one pass and 90% in ten. DPS puts
nearly all of them there, but misses the measured coordinate by 0.11 on average. The gradient
through the denoiser is a finite difference, not backpropagation, and nothing here is an image.

*References:* C. Meng et al., "SDEdit: Guided image synthesis and editing with stochastic
differential equations", *ICLR* (2022), `arXiv:2108.01073 <https://arxiv.org/abs/2108.01073>`__.
A. Lugmayr et al., "RePaint: Inpainting using denoising diffusion probabilistic models",
*CVPR* 11451-11461 (2022), `arXiv:2201.09865 <https://arxiv.org/abs/2201.09865>`__.
H. Chung, J. Kim, M. T. McCann, M. L. Klasky and J. C. Ye, "Diffusion posterior sampling for
general noisy inverse problems", *ICLR* (2023),
`arXiv:2209.14687 <https://arxiv.org/abs/2209.14687>`__.

.. minigallery:: ../../examples/diffusion/guidance/plot_22_inverse_problems.py

2022 -- Elucidating the design space (EDM)
------------------------------------------

Tero Karras, Miika Aittala, Timo Aila and Samuli Laine separated the choices that earlier
papers had tangled together. They wrote the ODE in terms of the noise level
:math:`\sigma`, preconditioned the network so its inputs and targets have unit variance,
and spaced the levels as

.. math::

   \sigma_i = \Big(\sigma_{\max}^{1/\rho}
   + \tfrac{i}{N - 1}\big(\sigma_{\min}^{1/\rho} - \sigma_{\max}^{1/\rho}\big)\Big)^\rho,
   \qquad \rho = 7,

then sampled with Heun's second-order method. State-of-the-art samples came in 35 network
evaluations.

*Implementation:* :func:`generativeaikit.diffusion.systems.edm.karras_sigmas`,
:func:`~generativeaikit.diffusion.systems.edm.edm_precondition`,
:func:`~generativeaikit.diffusion.systems.edm.edm_loss` and
:func:`~generativeaikit.diffusion.systems.edm.edm_sample` (Euler or Heun), with the ring's exact
denoiser as an oracle. Heun beats Euler only from about 31 evaluations, and Karras levels
beat uniform ones throughout. A learned ScoreMLP reaches an MMD of 0.001 in 35 evaluations.
Stochastic churn is left out.

*References:* T. Karras, M. Aittala, T. Aila and S. Laine, "Elucidating the design space of
diffusion-based generative models", *NeurIPS* (2022),
`arXiv:2206.00364 <https://arxiv.org/abs/2206.00364>`__.

.. minigallery:: ../../examples/diffusion/fast/plot_14_edm.py

2022 -- Fast ODE solvers (DPM-Solver)
-------------------------------------

Cheng Lu and co-authors noticed that half of the probability flow ODE is linear and can be
solved exactly. In terms of the half log-SNR :math:`\lambda = \log(\alpha/\sigma)`, what
remains is an exponentially weighted integral of the network:

.. math::

   x_t = \frac{\alpha_t}{\alpha_s}\, x_s - \alpha_t \int_{\lambda_s}^{\lambda_t}
   e^{-\lambda}\, \hat\varepsilon_\theta(\hat x_\lambda, \lambda)\, d\lambda .

Expanding the network in :math:`\lambda` gives solvers of order one, two and three, and the
first is DDIM. DPM-Solver++ predicts the clean data instead and reuses the previous
evaluation, which keeps it stable under strong guidance. These solvers brought sampling from
hundreds of network calls to about 10 to 20, with no retraining.

*Implementation:* :func:`~generativeaikit.diffusion.systems.solvers.dpm_solver_sample` and
:func:`~generativeaikit.diffusion.systems.solvers.dpm_solver_pp_sample`. With the ring's exact score the measured orders are 1.0, 2.0
and 2.7, and 1.9 for the multistep solver. High order does not help at every budget: with 12
evaluations DPM-Solver-3 is worse than DDIM (0.33 against 0.15) and the multistep solver is
best (0.07). The adaptive step size and the thresholding of the papers are left out.

*References:* C. Lu, Y. Zhou, F. Bao, J. Chen, C. Li and J. Zhu, "DPM-Solver: A fast ODE solver
for diffusion probabilistic model sampling in around 10 steps", *NeurIPS* (2022),
`arXiv:2206.00927 <https://arxiv.org/abs/2206.00927>`__. C. Lu et al., "DPM-Solver++: Fast
solver for guided sampling of diffusion probabilistic models" (2022),
`arXiv:2211.01095 <https://arxiv.org/abs/2211.01095>`__.

.. minigallery:: ../../examples/diffusion/fast/plot_21_dpm_solver.py

2022 -- Progressive distillation
--------------------------------

Tim Salimans and Jonathan Ho halved the number of sampling steps repeatedly. A student
initialized from the teacher learns to match two deterministic teacher DDIM steps with one
of its own. It then becomes the teacher for the next round:

.. math::

   \tilde x = \frac{z_{t''} - (\sigma_{t''}/\sigma_t)\, z_t}
   {\alpha_{t''} - (\sigma_{t''}/\sigma_t)\, \alpha_t}, \qquad
   \mathcal L = w(\lambda_t)\, \big\|\tilde x - \hat x_\eta(z_t)\big\|^2 .

Each round costs a fraction of the original training, and 8192 steps shrink to 4.

*Implementation:* :func:`generativeaikit.diffusion.systems.distill.distillation_target`,
:func:`~generativeaikit.diffusion.systems.distill.distillation_loss` and
:func:`~generativeaikit.diffusion.systems.distill.denoiser_sample` on the cosine
:func:`~generativeaikit.diffusion.systems.distill.cosine_alpha_sigma`. The first teacher is the
ring's exact denoiser, and four rounds take 16 steps to 1. The one-step student's MMD
(about 0.015) is far below the exact one-step DDIM's (1.1).

*References:* T. Salimans and J. Ho, "Progressive distillation for fast sampling of
diffusion models", *ICLR* (2022), `arXiv:2202.00512 <https://arxiv.org/abs/2202.00512>`__.

.. minigallery:: ../../examples/diffusion/fast/plot_15_distillation.py

2022 -- Diffusion transformers
------------------------------

William Peebles and Saining Xie replaced the U-Net with a vision transformer over patches
of the latent image. The timestep and class condition each block through adaLN-Zero:
scale, shift and gate are regressed from the conditioning vector :math:`c`, and the gate
starts at zero, so every block starts as the identity,

.. math::

   h \leftarrow h + \alpha(c) \odot \operatorname{Attn}\big(\operatorname{LN}(h)
   (1 + \gamma(c)) + \beta(c)\big).

Sample quality tracked the transformer's compute, which gave diffusion the scaling
behaviour of language models.

*Implementation:* :class:`generativeaikit.diffusion.systems.networks.TinyDiT` with 2x2 patches on
16x16 pixel images (no latent space) from the ``dit`` checkpoint. Its held-out
denoising loss (0.029) is half the U-Net's (0.059), with twice the parameters.

*References:* W. Peebles and S. Xie, "Scalable diffusion models with transformers", *ICCV*
(2023), `arXiv:2212.09748 <https://arxiv.org/abs/2212.09748>`__.

.. minigallery:: ../../examples/diffusion/images/plot_16_dit.py

2023 -- ControlNet
------------------

Lvmin Zhang, Anyi Rao and Maneesh Agrawala taught a finished text-to-image model to follow
edges, depth maps and poses. The pretrained network is frozen. A trainable copy of its layers
also reads the condition :math:`c`, and rejoins it through layers :math:`Z` whose weights start
at zero:

.. math::

   h_l = F_l(h_{l-1}; \theta) + Z_l\big(\tilde F_l(\tilde h_{l-1}, c; \theta_c)\big),
   \qquad Z_l = 0 \text{ at the start.}

Training therefore starts at the pretrained model and cannot damage it. One base model can
serve many conditions, each a separate add-on, which is how the method spread.

*Implementation:* :class:`~generativeaikit.diffusion.systems.controlnet.ControlNet` wraps a
:class:`~generativeaikit.diffusion.systems.networks.ScoreMLP`. The base is trained on the ring
without labels, and the condition is a direction, learned from 256 pairs. Samples on the
requested mode go from 12% to 99%, and the base is unchanged to the last bit. The network is
small and fully connected, without the U-Net's skip connections. On this toy problem the
control is no better than a conditional model trained from scratch: the saving the paper
reports is for large models.

*References:* L. Zhang, A. Rao and M. Agrawala, "Adding conditional control to text-to-image
diffusion models", *ICCV* 3813-3824 (2023),
`arXiv:2302.05543 <https://arxiv.org/abs/2302.05543>`__.

.. minigallery:: ../../examples/diffusion/guidance/plot_25_controlnet.py

2023 -- Consistency models
--------------------------

Yang Song, Prafulla Dhariwal, Mark Chen and Ilya Sutskever trained a network that maps any
point on a probability-flow trajectory straight to the trajectory's origin. Its
parameterization forces the boundary condition :math:`f(x, \epsilon) = x`, and training
makes adjacent points on a trajectory agree:

.. math::

   \mathcal L = \mathbb E\, d\big(f_\theta(x_{t_{n+1}}, t_{n+1}),\
   f_{\theta^-}(\hat x_{t_n}, t_n)\big),

with :math:`\theta^-` an exponential moving average. One evaluation gives a sample. A few
more, alternating denoising with fresh noise, refine it.

*Implementation:* :func:`generativeaikit.diffusion.systems.consistency.consistency_fn`,
:func:`~generativeaikit.diffusion.systems.consistency.consistency_loss` (distillation from the exact
ODE), :func:`~generativeaikit.diffusion.systems.consistency.ema_update` and
:func:`~generativeaikit.diffusion.systems.consistency.consistency_sample` for multistep plans, with
a squared-error metric in place of LPIPS. One step gives an MMD of 0.055 and three give
0.007, against 0.1 for the exact ODE with three steps.

*References:* Y. Song, P. Dhariwal, M. Chen and I. Sutskever, "Consistency models", *ICML*
(2023), `arXiv:2303.01469 <https://arxiv.org/abs/2303.01469>`__.

.. minigallery:: ../../examples/diffusion/fast/plot_17_consistency.py

2023 -- Masked and score-entropy text diffusion (SEDD, MDLM)
------------------------------------------------------------

Tokens have no gradient, so a discrete model needs a substitute for the score. Aaron Lou,
Chenlin Meng and Stefano Ermon learned the *ratios*
:math:`s_\theta(x)_y \approx r_y = p_t(y)/p_t(x)` between sequences that differ in one token,
with a loss that keeps them positive:

.. math::

   \mathcal L_{\text{SE}} = \mathbb E \sum_{y \ne x} w_{xy}
   \Big( s_y - r_y - r_y \log \frac{s_y}{r_y} \Big) .

Subham Sahoo and co-authors (MDLM, 2024) then showed that when the noise only masks tokens,
the bound becomes a weighted average of ordinary masked-language-model losses. These models
came close to autoregressive ones of the same size, and prepared the large masked models that
followed.

*Implementation:* :func:`~generativeaikit.diffusion.systems.sedd.score_entropy`, :func:`~generativeaikit.diffusion.systems.sedd.absorbing_ratios` and
:func:`~generativeaikit.diffusion.systems.sedd.mdlm_sample`, on the 14 balanced bracket strings of length 8, whose exact conditionals
come from :func:`~generativeaikit.diffusion.systems.sedd.exact_logits`. The example checks that the score entropy is the masked
cross-entropy times :math:`(1-t)/t`, and that the masked bound gives 2.65 nats where the exact
entropy is :math:`\log 14 = 2.64`. Balanced samples rise from 29% in one step to 98% in 64,
because tokens revealed together are drawn independently. No network is trained here.

*References:* A. Lou, C. Meng and S. Ermon, "Discrete diffusion modeling by estimating the
ratios of the data distribution", *ICML* (2024),
`arXiv:2310.16834 <https://arxiv.org/abs/2310.16834>`__. S. S. Sahoo et al., "Simple and
effective masked diffusion language models", *NeurIPS* (2024),
`arXiv:2406.07524 <https://arxiv.org/abs/2406.07524>`__.

.. minigallery:: ../../examples/diffusion/text/plot_24_masked_text_diffusion.py

2023 -- Distribution matching distillation
------------------------------------------

Tianwei Yin and co-authors dropped the requirement that a one-step student follow its
teacher's trajectories, and asked only that the distribution of its samples be right. The
gradient of the divergence between generated and real points, both noised, is a difference of
two scores:

.. math::

   \nabla_\theta\, \mathrm{KL}(p_{\text{fake}} \,\Vert\, p_{\text{real}}) = \mathbb E\Big[
   w_t\,\alpha_t \big(s_{\text{fake}}(x_t) - s_{\text{real}}(x_t)\big)
   \frac{\partial G_\theta(z)}{\partial \theta}\Big] .

The pretrained model gives the real score, and a second model, trained along the way on the
student's own output, gives the fake one. A regression loss on a few teacher pairs keeps the
student from dropping modes. The result was one-step image generation close in quality to the
many-step teacher.

*Implementation:* :func:`~generativeaikit.diffusion.systems.dmd.dmd_gradient`, :func:`~generativeaikit.diffusion.systems.dmd.dmd_loss` and :func:`~generativeaikit.diffusion.systems.dmd.x_loss`. A student
trained on 16 teacher pairs alone puts 57% of its samples on a mode, with an MMD of 0.038.
Adding the distribution matching gradient gives 72% and 0.013, with the modes evenly covered.
The teacher with 32 steps reaches 99% and 0.001, so one step still leaves points between the
modes. The regression uses a squared error instead of the paper's perceptual loss.

*References:* T. Yin, M. Gharbi, R. Zhang, E. Shechtman, F. Durand, W. T. Freeman and T. Park,
"One-step diffusion with distribution matching distillation", *CVPR* 6613-6623 (2024),
`arXiv:2311.18828 <https://arxiv.org/abs/2311.18828>`__.

.. minigallery:: ../../examples/diffusion/fast/plot_26_dmd.py

2025 -- Large language diffusion models (LLaDA)
-----------------------------------------------

Shen Nie, Fengqi Zhu, Zebin You and colleagues trained an 8B-parameter masked diffusion
language model from scratch, competitive with autoregressive models of the same size. A
time :math:`t \sim U(0, 1)` masks each token with probability :math:`t`, and a
bidirectional transformer with no time input predicts the masks under a likelihood bound:

.. math::

   -\log p_\theta(x_0) \le -\mathbb E_{t, x_t}\Big[\frac1t \sum_i
   \mathbf 1[x_t^i = \mathrm M]\, \log p_\theta(x_0^i \mid x_t)\Big].

Sampling unmasks a fully masked response over a fixed number of steps, re-masking the
least confident predictions. The model does not suffer the "reversal curse" of
left-to-right models.

*Implementation:* :func:`generativeaikit.diffusion.systems.masked.masked_loss` (with a prompt
length for SFT) and :func:`~generativeaikit.diffusion.systems.masked.llada_sample`, with
low-confidence or random re-masking. An 18k-parameter
:class:`~generativeaikit.diffusion.systems.networks.TokenDenoiser` from the ``llada`` checkpoint is
trained on Dyck strings. At 12 steps low-confidence re-masking makes 80% of samples
balanced, against 43% for random re-masking. Semi-autoregressive block sampling is left
out.

*References:* S. Nie, F. Zhu, Z. You, X. Zhang, J. Ou, J. Hu, J. Zhou, Y. Lin, J.-R. Wen
and C. Li, "Large language diffusion models", *NeurIPS* (2025),
`arXiv:2502.09992 <https://arxiv.org/abs/2502.09992>`__.

.. minigallery:: ../../examples/diffusion/text/plot_18_llada.py

2026 -- Continuous latent diffusion language models (Cola DLM)
--------------------------------------------------------------

Masked diffusion works on the tokens themselves. Cola DLM goes back to continuous Gaussian
diffusion by changing the space: a text VAE encodes sequences into continuous latents, a
diffusion prior (a block-causal DiT) models them, and the decoder maps sampled latents
back to tokens,

.. math::

   x \sim p_\psi(x \mid z_0), \qquad z_0 \sim p_\theta(z_0), \qquad
   \mathcal L_{\text{VAE}} = -\mathbb E_{q(z \mid x)} \log p_\psi(x \mid z)
   + \beta\, \mathrm{KL}\big(q(z \mid x) \,\|\, \mathcal N(0, I)\big).

The text is generated as a whole, in a smooth space where image-diffusion tools apply
unchanged.

*Implementation:* :func:`generativeaikit.diffusion.systems.cola.vae_loss`,
:func:`~generativeaikit.diffusion.systems.cola.encode_latents` and
:func:`~generativeaikit.diffusion.systems.cola.latent_sample`, with a
:class:`~generativeaikit.diffusion.systems.networks.TextVAE` and an MLP prior from the ``cola``
checkpoint. A sequence is one 16-dimensional latent block. The VAE reconstructs held-out
strings exactly. Decoded prior samples are balanced 23% of the time, against 9% for
Gaussian latents with matched moments. The block-causal structure is left out.

*References:* Guo, Zhao, Zhao et al., "Continuous latent diffusion language model" (2026),
`arXiv:2605.06548 <https://arxiv.org/abs/2605.06548>`__.

.. minigallery:: ../../examples/diffusion/text/plot_19_cola.py
