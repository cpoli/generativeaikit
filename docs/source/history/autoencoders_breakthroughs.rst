Autoencoders: breakthroughs
===========================

.. include:: /_generated/nav/autoencoders.rst

.. epigraph::

   "High-dimensional data can be converted to low-dimensional codes by training a
   multilayer neural network with a small central layer to reconstruct
   high-dimensional input vectors."
   -- Hinton and Salakhutdinov, 2006

An autoencoder learns a code by trying to reproduce its input through a bottleneck.
This page follows two lines of work that kept crossing. The first is energy-based: the
Boltzmann machine of 1985 learned hidden codes as the states of stochastic units, the
restricted Boltzmann machine made it tractable, and contrastive divergence and the deep
belief net of 2006 made it practical, with the Helmholtz machine's wake-sleep rule as
the first recognition network trained beside a generative one. The second is
deterministic: a linear autoencoder recovers principal components, a nonlinear one
bends them, and a denoising one learns the score of the data. Beside them run the
linear models with a probabilistic reading: sparse coding, which explains each image by
a few features, and probabilistic PCA, the linear ancestor of the variational
autoencoder.

The two lines meet in the variational autoencoder of 2013, a recognition network and a
generative network trained on one bound. Its descendants tighten the bound (IWAE),
diagnose its failure on text (posterior collapse), trade rate against distortion
(beta-VAE), and replace the Gaussian code by a discrete one (VQ-VAE, VQ-VAE-2) that an
autoregressive prior can model. Others hand it a class label, match the prior with a
critic or a kernel instead of a KL term, relax discrete choices so that gradients pass,
and stack several layers of latents. The masked autoencoder of 2021 brings the idea to
transformers as a pretraining task.

Each entry links the code and a gallery example. The models are tiny: Boltzmann
machines and RBMs small enough that the partition function is an exact sum, VAEs on
8x8 seven-segment digits, a sentence VAE on a four-topic synthetic language, all with
at most a few tens of thousands of parameters and run in seconds. That scale is what
makes the exact checks possible; it also means some effects of the papers (a hierarchy
of codes, disentanglement) do not appear or are small, and the entries say so.

.. contents:: Timeline
   :local:
   :depth: 1

1985 -- Ackley, Hinton and Sejnowski's Boltzmann machine
---------------------------------------------------------

A Boltzmann machine is a network of symmetric, stochastic binary units with energy
:math:`E(s) = -\tfrac12 s^\top W s - b^\top s` and distribution
:math:`p(s) \propto e^{-E(s)}`. Clamping the visible units to data and letting the
hidden ones settle, then letting all of them run free, gives the learning rule

.. math::

    \frac{\partial \log p(v)}{\partial W_{ij}}
    = \langle s_i s_j \rangle_{\text{data}} - \langle s_i s_j \rangle_{\text{model}}.

Both terms are local correlations, so the rule needs no backward pass. The paper's
showcase was the *encoder problem*: two groups of visible units joined only through a
few hidden ones, which must invent a binary code to pass each pattern across.

*Implementation:* :func:`~generativeaikit.autoencoders.systems.boltzmann.boltzmann_machine`,
:func:`~generativeaikit.autoencoders.systems.boltzmann.train_boltzmann` and
:func:`~generativeaikit.autoencoders.systems.boltzmann.conditional_marginals`, with the 4-2-4
connectivity of :func:`~generativeaikit.autoencoders.systems.boltzmann.encoder_mask`. With 10
units both expectations are exact sums over :math:`2^{10}` states rather than the
paper's simulated annealing, so the log-likelihood can be checked against its optimum
:math:`\log \tfrac14`.

*References:* D. H. Ackley, G. E. Hinton and T. J. Sejnowski, "A learning algorithm
for Boltzmann machines", *Cognitive Science* 9 (1), 147--169, 1985.

.. minigallery:: ../../examples/autoencoders/energy/plot_01_boltzmann_encoder.py

1986 -- Smolensky's harmonium, the restricted Boltzmann machine
---------------------------------------------------------------

Removing the visible-visible and hidden-hidden links leaves a bipartite graph in which
the hidden units are independent given the visible ones, and vice versa. Summing the
hidden units out gives a closed-form free energy:

.. math::

    E(v, h) = -v^\top W h - b^\top v - c^\top h, \qquad
    F(v) = -b^\top v - \sum_j \log\big(1 + e^{c_j + v^\top W_{:j}}\big),

with :math:`p(v) = e^{-F(v)} / Z`. Gibbs sampling alternates whole layers, and the
data term of the gradient needs no sampling at all. Smolensky called it the harmonium;
the name restricted Boltzmann machine came later.

*Implementation:* :class:`~generativeaikit.autoencoders.core.base.RBM`,
:func:`~generativeaikit.autoencoders.systems.rbm.rbm_free_energy`,
:func:`~generativeaikit.autoencoders.systems.rbm.rbm_log_partition` and
:func:`~generativeaikit.autoencoders.systems.rbm.train_rbm` with the exact gradient, on the 30
4x4 bars-and-stripes images. :math:`Z` is a sum over the smaller layer, so the
probabilities of all :math:`2^{16}` images are checked to sum to one.

*References:* P. Smolensky, "Information processing in dynamical systems: foundations
of harmony theory", in D. E. Rumelhart and J. L. McClelland (eds.), *Parallel
Distributed Processing*, vol. 1, ch. 6, MIT Press, 1986.

.. minigallery:: ../../examples/autoencoders/energy/plot_02_harmonium.py

1988 -- Bourlard and Kamp: a linear autoencoder is PCA
------------------------------------------------------

A network :math:`x \mapsto D E x` with a :math:`k`-unit linear bottleneck, trained on
squared error, can do no better than the best rank-:math:`k` approximation of the
data. By the Eckart--Young theorem that is the projection onto the top :math:`k`
principal components:

.. math::

    \min_{D, E} \sum_n \|x_n - D E x_n\|^2 = \sum_{i > k} \sigma_i^2,
    \qquad \operatorname{span}(D) = \operatorname{span}(u_1, \ldots, u_k).

Baldi and Hornik showed in 1989 that every other critical point is a saddle, so
gradient descent finds this subspace. It finds the subspace, not the components: any
invertible :math:`k \times k` mixing of the code is just as good.

*Implementation:* :class:`~generativeaikit.autoencoders.systems.autoencoder.Autoencoder` and
:func:`~generativeaikit.autoencoders.systems.autoencoder.train_autoencoder`, compared with an
SVD through the principal angles of :func:`~generativeaikit.autoencoders.utils.linalg.principal_angles`.
The paper also allowed nonlinear hidden units and showed they do not help; here only
the linear case is trained.

*References:* H. Bourlard and Y. Kamp, "Auto-association by multilayer perceptrons and
singular value decomposition", *Biological Cybernetics* 59, 291--294, 1988; P. Baldi
and K. Hornik, "Neural networks and principal component analysis: learning from
examples without local minima", *Neural Networks* 2 (1), 53--58, 1989.

.. minigallery:: ../../examples/autoencoders/deterministic/plot_03_linear_autoencoder_pca.py

1991 -- Kramer's nonlinear PCA
------------------------------

Since a linear bottleneck can only find a flat subspace, Kramer added nonlinear
*mapping* layers on both sides of it. The encoder :math:`G` and decoder :math:`H` are
each a hidden layer of sigmoid units, and the bottleneck is a curve or surface fitted
to the data:

.. math::

    \min_{G, H} \sum_n \|x_n - H(G(x_n))\|^2, \qquad
    G: \mathbb R^d \to \mathbb R^k, \; H: \mathbb R^k \to \mathbb R^d.

Without the mapping layers a nonlinear bottleneck alone adds nothing; with them, a
one-unit code can follow a curved one-dimensional manifold.

*Implementation:* :class:`~generativeaikit.autoencoders.systems.autoencoder.Autoencoder` with
sizes ``(2, 16, 1)`` on points along an arc, against a ``(2, 1)`` linear model. Kramer
used process-engineering data and a five-layer network trained with conjugate
gradients; here one hidden layer of ``tanh`` units and Adam.

*References:* M. A. Kramer, "Nonlinear principal component analysis using
autoassociative neural networks", *AIChE Journal* 37 (2), 233--243, 1991.

.. minigallery:: ../../examples/autoencoders/deterministic/plot_04_kramer_nonlinear_pca.py

1995 -- Hinton, Dayan, Frey and Neal's wake-sleep algorithm
-----------------------------------------------------------

The Helmholtz machine pairs a top-down generative network :math:`p(v, h)` with a
bottom-up recognition network :math:`q(h \mid v)`. In the *wake* phase the recognition
net infers codes for data and the generative net learns to produce the data from them.
In the *sleep* phase the generative net dreams :math:`(h, v)` pairs and the
recognition net learns to invert them. Both updates are local delta rules:

.. math::

    \text{wake: } \max_\theta\, \mathbb E_{q(h\mid v)} \log p_\theta(v, h), \qquad
    \text{sleep: } \max_\phi\, \mathbb E_{p(h, v)} \log q_\phi(h \mid v).

The wake phase climbs the free-energy bound on :math:`\log p(v)`; the sleep phase
minimizes the KL divergence in the wrong direction, so the pair has no single objective.

*Implementation:* :func:`~generativeaikit.autoencoders.systems.helmholtz.init_helmholtz`,
:func:`~generativeaikit.autoencoders.systems.helmholtz.wake_sleep` and
:func:`~generativeaikit.autoencoders.systems.helmholtz.helmholtz_log_likelihood` on the 3x3
bars of the paper. With 7 latent units the exact KL from the data distribution is
tracked in bits, which the paper reported only for small cases.

*References:* G. E. Hinton, P. Dayan, B. J. Frey and R. M. Neal, "The wake-sleep
algorithm for unsupervised neural networks", *Science* 268 (5214), 1158--1161, 1995;
P. Dayan, G. E. Hinton, R. M. Neal and R. S. Zemel, "The Helmholtz machine", *Neural
Computation* 7 (5), 889--904, 1995.

.. minigallery:: ../../examples/autoencoders/energy/plot_05_helmholtz_wake_sleep.py

1996 -- Olshausen and Field's sparse coding
-------------------------------------------

Which features should describe an image? Olshausen and Field asked for a dictionary
:math:`D` from which every patch can be rebuilt using only a few atoms:

.. math::

    \min_{D,\,a} \; \tfrac12 \lVert x - a D \rVert^2 + \lambda \lVert a \rVert_1 .

Trained on natural images, the atoms came out localized, oriented and band-pass, like
the receptive fields of simple cells in the primary visual cortex. Principal components
of the same patches cover the whole patch. The idea returned in the sparse autoencoders
that now look for features inside language models.

*Implementation:* :func:`~generativeaikit.autoencoders.systems.sparse_coding.dead_leaves_patches`,
:func:`~generativeaikit.autoencoders.systems.sparse_coding.whiten`,
:func:`~generativeaikit.autoencoders.systems.sparse_coding.sparse_codes` and
:func:`~generativeaikit.autoencoders.systems.sparse_coding.train_sparse_coding`, on
synthetic "dead leaves" images of overlapping discs. The atoms are small marks of about 7
effective pixels, many of them edges, against 28 for principal components. The 8x8
patches are too small to show the paper's range of scales.

*References:* B. A. Olshausen and D. J. Field, "Emergence of simple-cell receptive field
properties by learning a sparse code for natural images", *Nature* 381 (6583), 607--609,
1996.

.. minigallery:: ../../examples/autoencoders/deterministic/plot_16_sparse_coding.py

1999 -- Tipping and Bishop's probabilistic PCA
----------------------------------------------

PCA is a projection, not a model of the data. Tipping and Bishop showed that it is the
maximum-likelihood solution of one, a Gaussian latent mapped linearly with equal noise
on every feature:

.. math::

    z \sim \mathcal N(0, I), \quad x \mid z \sim \mathcal N(W z + \mu, \sigma^2 I)
    \quad\Longrightarrow\quad x \sim \mathcal N(\mu, W W^\top + \sigma^2 I).

The noise variance is the average variance of the discarded components. With a
likelihood, the number of components can be chosen on new data, and EM can fit the model
without an eigendecomposition. Replace the linear map by a network and the exact
posterior by a learned one, and the result is a variational autoencoder.

*Implementation:* :func:`~generativeaikit.autoencoders.systems.ppca.fit_ppca`,
:func:`~generativeaikit.autoencoders.systems.ppca.fit_ppca_em`,
:func:`~generativeaikit.autoencoders.systems.ppca.ppca_posterior`,
:func:`~generativeaikit.autoencoders.systems.ppca.ppca_log_likelihood` and
:func:`~generativeaikit.autoencoders.systems.ppca.ppca_sample`, on ten features
driven by three factors. The likelihood of new data peaks at three components, while the
reconstruction error of PCA keeps falling. Mixtures of these models and missing data are
not covered.

*References:* M. E. Tipping and C. M. Bishop, "Probabilistic principal component analysis",
*Journal of the Royal Statistical Society: Series B* 61 (3), 611--622, 1999.

.. minigallery:: ../../examples/autoencoders/variational/plot_17_probabilistic_pca.py

2002 -- Hinton's contrastive divergence
---------------------------------------

The model term of the RBM gradient needs equilibrium samples, which Gibbs sampling
reaches slowly. Contrastive divergence starts the chain at the data and stops after
:math:`k` steps:

.. math::

    \Delta W \propto \langle v h^\top \rangle_{\text{data}} - \langle v h^\top \rangle_k,
    \qquad
    \mathrm{CD}_k = \mathrm{KL}(p_0 \,\|\, p_\infty) - \mathrm{KL}(p_k \,\|\, p_\infty).

The update is biased and follows no objective exactly, yet CD-1 trains RBMs well.
Persistent CD (Tieleman, 2008) keeps one set of chains running across updates instead
of restarting them at the data.

*Implementation:* :func:`~generativeaikit.autoencoders.systems.rbm.rbm_cd_gradient` against
:func:`~generativeaikit.autoencoders.systems.rbm.rbm_exact_gradient`, and
:func:`~generativeaikit.autoencoders.systems.rbm.train_rbm` with ``method="exact"``, ``"cd"``
and ``"pcd"``. The bias is measured exactly on a strongly coupled RBM, which the paper
could only argue for.

*References:* G. E. Hinton, "Training products of experts by minimizing contrastive
divergence", *Neural Computation* 14 (8), 1771--1800, 2002; T. Tieleman, "Training
restricted Boltzmann machines using approximations to the likelihood gradient",
*ICML*, 2008.

.. minigallery:: ../../examples/autoencoders/energy/plot_06_contrastive_divergence.py

2006 -- Hinton, Osindero and Teh's deep belief net
--------------------------------------------------

Train an RBM, freeze it, and train a second RBM on the hidden activities of the first.
Initialized as the transpose of the first, the second RBM leaves the model unchanged;
any improvement in it raises a variational lower bound on the data log-likelihood:

.. math::

    \log p(v) \ge \mathbb E_{q(h \mid v)}\big[\log p(h) + \log p(v \mid h)\big]
    + H\big(q(h \mid v)\big).

Stacking layers this way also pretrained the deep autoencoders of the next entry.

*Implementation:* :class:`~generativeaikit.autoencoders.core.base.DBN`,
:func:`~generativeaikit.autoencoders.systems.dbn.transpose_rbm`,
:func:`~generativeaikit.autoencoders.systems.dbn.greedy_pretrain`,
:func:`~generativeaikit.autoencoders.systems.dbn.dbn_variational_bound` and
:func:`~generativeaikit.autoencoders.systems.dbn.dbn_log_likelihood`, two layers on 3x3 bars and
stripes, small enough that the bound and the exact likelihood are both computed. The
paper's MNIST network and up-down fine-tuning are not reproduced.

*References:* G. E. Hinton, S. Osindero and Y.-W. Teh, "A fast learning algorithm for
deep belief nets", *Neural Computation* 18 (7), 1527--1554, 2006.

.. minigallery:: ../../examples/autoencoders/energy/plot_07_deep_belief_net.py

2006 -- Hinton and Salakhutdinov's deep autoencoder
---------------------------------------------------

Autoencoders with several hidden layers should beat PCA, but from random weights the
gradient that reached the first layers was tiny. Hinton and Salakhutdinov pretrained a
stack of restricted Boltzmann machines, unrolled it into an encoder and a decoder with
transposed weights, and only then used backpropagation:

.. math::

    x \xrightarrow{W_1} h_1 \xrightarrow{W_2} \cdots \rightarrow \text{code}
    \rightarrow \cdots \xrightarrow{W_2^\top} \hat h_1 \xrightarrow{W_1^\top} \hat x .

The codes were far better than principal components of the same size. The paper helped to
restart interest in deep networks. Better initial scales, rectified units and
normalization later made the pretraining unnecessary.

*Implementation:* :func:`~generativeaikit.autoencoders.systems.deep_autoencoder.pretrain_stack` and
:func:`~generativeaikit.autoencoders.systems.deep_autoencoder.unroll`, on 8x8 digits with a
code of three numbers. After the same fine-tuning, the pretrained network has a squared
error of about 0.6 per image, a randomly started one 4.9 and PCA 5.2. The code units are
sigmoids here too, where the paper used linear ones.

*References:* G. E. Hinton and R. R. Salakhutdinov, "Reducing the dimensionality of data with
neural networks", *Science* 313 (5786), 504--507, 2006.

.. minigallery:: ../../examples/autoencoders/deterministic/plot_18_deep_autoencoder.py

2008 -- Vincent, Larochelle, Bengio and Manzagol's denoising autoencoder
------------------------------------------------------------------------

An overcomplete autoencoder can copy its input. Corrupting the input and asking for the
clean version rules that out and forces the code to capture structure. For Gaussian
noise of scale :math:`\sigma`, Vincent showed in 2011 that the optimal denoiser points
along the score of the smoothed density:

.. math::

    r^*(\tilde x) = \tilde x + \sigma^2 \nabla_{\tilde x} \log p_\sigma(\tilde x),
    \qquad p_\sigma = p * \mathcal N(0, \sigma^2 I).

This link between denoising and score matching is the root of score-based diffusion
models.

*Implementation:* :func:`~generativeaikit.autoencoders.systems.autoencoder.corrupt`,
:func:`~generativeaikit.autoencoders.systems.autoencoder.optimal_linear_denoiser` (the Wiener
filter a linear denoiser must learn) and
:func:`~generativeaikit.autoencoders.systems.autoencoder.denoising_score`, checked against the
exact score of a Gaussian mixture. The paper used masking noise on images and stacked
the layers; here Gaussian noise on 2-d and 3-d points.

*References:* P. Vincent, H. Larochelle, Y. Bengio and P.-A. Manzagol, "Extracting and
composing robust features with denoising autoencoders", *ICML*, 2008; P. Vincent, "A
connection between score matching and denoising autoencoders", *Neural Computation* 23
(7), 1661--1674, 2011.

.. minigallery:: ../../examples/autoencoders/deterministic/plot_08_denoising_autoencoder.py

2013 -- Kingma and Welling's variational autoencoder
----------------------------------------------------

A VAE trains an encoder :math:`q_\phi(z \mid x)` and a decoder :math:`p_\theta(x \mid z)`
together on the evidence lower bound. Writing the Gaussian sample as
:math:`z = \mu + \sigma \odot \epsilon` with :math:`\epsilon \sim \mathcal N(0, I)` (the
*reparameterization trick*) moves the randomness out of the way of the gradient:

.. math::

    \log p(x) \ge \mathcal L(x)
    = \mathbb E_{\epsilon}\big[\log p_\theta(x \mid \mu + \sigma \odot \epsilon)\big]
    - \mathrm{KL}\big(q_\phi(z \mid x) \,\|\, \mathcal N(0, I)\big).

The gap is :math:`\mathrm{KL}(q_\phi(z \mid x) \,\|\, p(z \mid x))`. Rezende, Mohamed
and Wierstra published the same idea independently a few months later.

*Implementation:* :class:`~generativeaikit.autoencoders.systems.vae.VAE`,
:func:`~generativeaikit.autoencoders.systems.vae.reparameterize`,
:func:`~generativeaikit.autoencoders.systems.vae.elbo` and
:func:`~generativeaikit.autoencoders.systems.vae.train_vae`. The bound is tested against the
exact log-likelihood of a linear-Gaussian model and of a Bernoulli model with a 1-d
latent integrated by quadrature; the paper's MNIST and Frey faces are replaced by
seven-segment digits.

*References:* D. P. Kingma and M. Welling, "Auto-encoding variational Bayes",
*ICLR*, 2014, arXiv:1312.6114; D. J. Rezende, S. Mohamed and D. Wierstra, "Stochastic
backpropagation and approximate inference in deep generative models", *ICML*, 2014.

.. minigallery:: ../../examples/autoencoders/variational/plot_09_variational_autoencoder.py

2014 -- Kingma, Rezende, Mohamed and Welling's semi-supervised VAE
------------------------------------------------------------------

Give the class :math:`y` to both halves of a VAE and the latent only has to describe the
rest, so the class can be chosen when sampling. When the label is missing, a classifier
:math:`q(y \mid x)` stands in for it and the bound averages over the classes:

.. math::

    \log p(x) \ge \sum_y q(y \mid x)\, \mathcal L(x, y) + H\big(q(y \mid x)\big).

Unlabelled data then trains the classifier as well. Sohn, Lee and Yan developed the
conditional VAE for structured outputs the following year.

*Implementation:* :class:`~generativeaikit.autoencoders.systems.conditional_vae.ConditionalVAE` and
:func:`~generativeaikit.autoencoders.systems.conditional_vae.train_conditional_vae`. On clean digits,
90% of the samples look like the requested class. With one label per class and 2,000
unlabelled images, accuracy rises from about 0.55 to 0.81. That task has one position per
digit and 5% flipped pixels; unlabelled data did not help when the digits were shifted at
random.

*References:* D. P. Kingma, D. J. Rezende, S. Mohamed and M. Welling, "Semi-supervised learning
with deep generative models", *NIPS* 27, 2014, arXiv:1406.5298; K. Sohn, H. Lee and
X. Yan, "Learning structured output representation using deep conditional generative
models", *NIPS* 28, 2015.

.. minigallery:: ../../examples/autoencoders/variational/plot_19_conditional_vae.py

2015 -- Burda, Grosse and Salakhutdinov's importance-weighted autoencoder
-------------------------------------------------------------------------

Averaging :math:`k` importance weights inside the logarithm gives a family of bounds
that tighten monotonically towards the log-likelihood:

.. math::

    \mathcal L_k(x) = \mathbb E\Big[\log \frac1k \sum_{i=1}^k
    \frac{p(x, z_i)}{q(z_i \mid x)}\Big],
    \qquad \mathcal L_1 \le \mathcal L_k \le \mathcal L_{k+1} \le \log p(x).

Training on :math:`\mathcal L_k` rather than the ELBO lets the encoder spread its mass
more widely, since a sample that explains the data badly is outvoted rather than
penalized. The model improves; the ELBO, measured afterwards, often gets worse.

*Implementation:* :func:`~generativeaikit.autoencoders.systems.vae.iwae_bound` and
:func:`~generativeaikit.autoencoders.systems.vae.train_vae` with ``k``. The monotone bounds are
checked against an exact log-likelihood; the paper's two-stochastic-layer models are
replaced by a one-layer VAE.

*References:* Y. Burda, R. Grosse and R. Salakhutdinov, "Importance weighted
autoencoders", *ICLR*, 2016, arXiv:1509.00519.

.. minigallery:: ../../examples/autoencoders/variational/plot_10_importance_weighted_autoencoder.py

2015 -- Makhzani and colleagues' adversarial autoencoder
--------------------------------------------------------

A VAE pushes the posterior of every input towards the prior. The adversarial autoencoder
only asks that the codes of the whole data set look like the prior, and trains a critic to
tell the two apart. Tolstikhin and colleagues derived the same objective from optimal
transport, and offered a kernel distance as an alternative to the critic:

.. math::

    \min \; \mathbb E\, c\big(x, \mathrm{dec}(\mathrm{enc}(x))\big)
    + \lambda\, D\big(q(z), p(z)\big), \qquad q(z) = \mathbb E_x\, q(z \mid x).

Only samples from the prior are needed, never its density, and the encoder may be
deterministic.

*Implementation:* :func:`~generativeaikit.autoencoders.systems.wae.mmd`,
:func:`~generativeaikit.autoencoders.systems.wae.train_wae` and
:func:`~generativeaikit.autoencoders.systems.wae.sample_wae`, with both
penalties, on 8x8 digits with two latents. Samples from the plain autoencoder cover about
10 of the 100 distinct images, and either penalty raises that to about 70. With eight
latents, the samples were worse than those of a VAE.

*References:* A. Makhzani, J. Shlens, N. Jaitly, I. Goodfellow and B. Frey, "Adversarial
autoencoders", arXiv:1511.05644, 2015; I. Tolstikhin, O. Bousquet, S. Gelly and
B. Schölkopf, "Wasserstein auto-encoders", *ICLR* 2018, arXiv:1711.01558.

.. minigallery:: ../../examples/autoencoders/deterministic/plot_20_wasserstein_autoencoder.py

2016 -- Bowman and colleagues: posterior collapse in a sentence VAE
-------------------------------------------------------------------

With an autoregressive LSTM decoder, a VAE for sentences learns to ignore its code: the
decoder models the text alone, the KL term falls to zero, and :math:`q(z \mid x)`
becomes the prior. Bowman et al. countered it with *KL annealing*, a weight
:math:`\beta_t` that ramps from 0 to 1, and *word dropout*, which weakens the decoder by
hiding some of its previous words:

.. math::

    \mathcal L_t = \mathbb E_q[\log p(x \mid z)]
    - \beta_t\, \mathrm{KL}(q(z \mid x) \,\|\, p(z)), \qquad
    \beta_t = \min(1, t / T).

The KL term at the end of training is the number of nats the code carries about the
sentence; a collapsed model has close to none.

*Implementation:* :class:`~generativeaikit.autoencoders.systems.text_vae.TextVAE`,
:func:`~generativeaikit.autoencoders.systems.text_vae.train_text_vae` and
:func:`~generativeaikit.autoencoders.systems.vae.kl_annealing`, on the four-topic synthetic
language of :func:`~generativeaikit.autoencoders.utils.data.topic_sentences`. The topic gives a
known :math:`\log 4` nats to carry, and whether greedy decoding recovers it measures
collapse directly. GRU encoder and decoder instead of LSTMs.

*References:* S. R. Bowman, L. Vilnis, O. Vinyals, A. M. Dai, R. Jozefowicz and S.
Bengio, "Generating sentences from a continuous space", *CoNLL*, 2016,
arXiv:1511.06349.

.. minigallery:: ../../examples/autoencoders/variational/plot_11_posterior_collapse.py

2016 -- Sønderby and colleagues' ladder VAE
-------------------------------------------

Several layers of latents give the lower ones a flexible prior, but trained directly the
upper layers tend to go unused. The ladder VAE infers from the top down, like the
generator, and merges the evidence from the data with the prediction from above:

.. math::

    \mu = \frac{\hat\mu\, \hat\sigma^{-2} + \mu_p\, \sigma_p^{-2}}
    {\hat\sigma^{-2} + \sigma_p^{-2}}, \qquad
    \sigma^{-2} = \hat\sigma^{-2} + \sigma_p^{-2} .

It also phases in the KL terms during a warm-up. NVAE and the very deep VAE of 2020
scaled this top-down inference to dozens of layers and to photographs.

*Implementation:* :class:`~generativeaikit.autoencoders.systems.ladder.LadderVAE`,
:func:`~generativeaikit.autoencoders.systems.ladder.precision_weighted` and
:func:`~generativeaikit.autoencoders.systems.ladder.train_ladder_vae`, with four layers on
8x8 digits. The ladder's bound is better than bottom-up inference on each of three seeds,
by 0.2 to 0.7 nats. Without warm-up its upper layers switch off entirely.

*References:* C. K. Sønderby, T. Raiko, L. Maaløe, S. K. Sønderby and O. Winther, "Ladder
variational autoencoders", arXiv:1602.02282, 2016; A. Vahdat and J. Kautz, "NVAE: a deep
hierarchical variational autoencoder", *NeurIPS* 33, 2020, arXiv:2007.03898; R. Child,
"Very deep VAEs generalize autoregressive models and can outperform them on images",
arXiv:2011.10650, 2020.

.. minigallery:: ../../examples/autoencoders/variational/plot_22_ladder_vae.py

2016 -- Jang, Gu and Poole's Gumbel-softmax
-------------------------------------------

A random choice has no gradient. Adding Gumbel noise to the logits and taking the argmax
draws an exact sample, and replacing the argmax by a softmax at temperature :math:`\tau`
makes it differentiable:

.. math::

    y_i = \frac{\exp((\ell_i + g_i)/\tau)}{\sum_j \exp((\ell_j + g_j)/\tau)},
    \qquad g_i \sim \mathrm{Gumbel}(0, 1).

Maddison, Mnih and Teh published the same relaxation, as the Concrete distribution, at
the same time. A straight-through version uses the hard choice forwards and the soft
gradient backwards.

*Implementation:* :func:`~generativeaikit.autoencoders.systems.gumbel.gumbel_noise`,
:func:`~generativeaikit.autoencoders.systems.gumbel.gumbel_softmax`,
:func:`~generativeaikit.autoencoders.systems.gumbel.exact_categorical_gradient` and
:func:`~generativeaikit.autoencoders.systems.gumbel.categorical_gradients`. On a three-way
choice with a known gradient, the relaxed estimator is biased but gets steadily less noisy as
the temperature rises, and beats the unbiased score-function estimator from about 0.5
upwards. An autoencoder with four eight-way choices rebuilds digits with under one wrong
pixel.

*References:* E. Jang, S. Gu and B. Poole, "Categorical reparameterization with
Gumbel-softmax", arXiv:1611.01144, 2016; C. J. Maddison, A. Mnih and Y. W. Teh, "The
Concrete distribution: a continuous relaxation of discrete random variables",
arXiv:1611.00712, 2016.

.. minigallery:: ../../examples/autoencoders/discrete/plot_21_gumbel_softmax.py

2017 -- Higgins and colleagues' beta-VAE
----------------------------------------

Weighting the KL term by :math:`\beta > 1` limits how much information the code can
carry and, Higgins et al. argued, pushes each latent unit to encode one independent
factor of variation:

.. math::

    \mathcal L_\beta = \mathbb E_q[\log p(x \mid z)]
    - \beta\, \mathrm{KL}(q(z \mid x) \,\|\, \mathcal N(0, I)).

Read as rate (the KL) against distortion (the reconstruction), :math:`\beta` picks a
point on a rate-distortion curve. Locatello et al. showed in 2019 that disentanglement
cannot be identified without inductive biases, and that random seeds matter about as
much as :math:`\beta`.

*Implementation:* :func:`~generativeaikit.autoencoders.systems.vae.train_vae` with ``beta``,
:func:`~generativeaikit.autoencoders.systems.vae.active_units`,
:func:`~generativeaikit.autoencoders.systems.beta_vae.latent_traversal` and the paper's
classifier metric :func:`~generativeaikit.autoencoders.systems.beta_vae.disentanglement_score`
on synthetic sprites with four known factors. At this scale :math:`\beta` shows the
rate-distortion trade-off cleanly, but its effect on the disentanglement score is
smaller than the spread across seeds, in line with Locatello et al. rather than the
original claim.

*References:* I. Higgins, L. Matthey, A. Pal, C. Burgess, X. Glorot, M. Botvinick, S.
Mohamed and A. Lerchner, "beta-VAE: learning basic visual concepts with a constrained
variational framework", *ICLR*, 2017; F. Locatello et al., "Challenging common
assumptions in the unsupervised learning of disentangled representations", *ICML*,
2019.

.. minigallery:: ../../examples/autoencoders/variational/plot_12_beta_vae.py

2017 -- van den Oord, Vinyals and Kavukcuoglu's VQ-VAE
------------------------------------------------------

The VQ-VAE replaces the Gaussian code by the nearest of :math:`K` learned codebook
vectors. The argmin has no gradient, so the decoder's gradient is copied *straight
through* to the encoder, and two extra terms train the codebook and commit the encoder
to it:

.. math::

    \mathcal L = \|x - D(z_e + \mathrm{sg}[z_q - z_e])\|^2
    + \|\mathrm{sg}[z_e] - e_k\|^2 + \beta\, \|z_e - \mathrm{sg}[e_k]\|^2,

where :math:`\mathrm{sg}` stops the gradient. A discrete code avoids posterior collapse
by construction and gives a sequence of tokens that an autoregressive model can learn.

*Implementation:* :class:`~generativeaikit.autoencoders.systems.vq.VectorQuantizer`,
:func:`~generativeaikit.autoencoders.systems.vq.straight_through`,
:class:`~generativeaikit.autoencoders.systems.vq.VQVAE`,
:func:`~generativeaikit.autoencoders.systems.vq.train_vqvae` and
:func:`~generativeaikit.autoencoders.systems.vq.codebook_perplexity`. An MLP encoder emits four
code vectors per digit; the paper's convolutional encoders, PixelCNN prior and audio
experiments are out of scope.

*References:* A. van den Oord, O. Vinyals and K. Kavukcuoglu, "Neural discrete
representation learning", *NeurIPS*, 2017, arXiv:1711.00937.

.. minigallery:: ../../examples/autoencoders/discrete/plot_13_vq_vae.py

2019 -- Razavi, van den Oord and Vinyals's VQ-VAE-2
---------------------------------------------------

VQ-VAE-2 quantizes at two scales: a top code for global structure and a bottom code,
conditioned on it, for detail. Images are generated by sampling codes from learned
autoregressive priors and decoding them:

.. math::

    p(x) \approx \sum_{t, b} p(x \mid b, t)\, p(b \mid t)\, p(t), \qquad
    p(t) = \prod_i p(t_i \mid t_{<i}).

A prior's negative log-likelihood per code is at least the entropy of the code
distribution it models, and at most :math:`\log K` for a uniform guess.

*Implementation:* :class:`~generativeaikit.autoencoders.systems.vq.HierarchicalVQVAE`,
:func:`~generativeaikit.autoencoders.systems.prior.code_prior` (a small
:class:`~generativeaikit.neural.TinyGPT` over the codes),
:func:`~generativeaikit.autoencoders.systems.prior.train_code_prior`,
:func:`~generativeaikit.autoencoders.systems.prior.code_log_likelihood` and
:func:`~generativeaikit.autoencoders.systems.prior.sample_codes`. One prior models the top and
bottom codes as one sequence, in place of the paper's PixelCNN priors. At 8x8 the
hierarchy brings no measurable gain over a flat code; it is shown as a mechanism.

*References:* A. Razavi, A. van den Oord and O. Vinyals, "Generating diverse
high-fidelity images with VQ-VAE-2", *NeurIPS*, 2019, arXiv:1906.00446.

.. minigallery:: ../../examples/autoencoders/discrete/plot_14_vq_vae_2_prior.py

2021 -- He and colleagues' masked autoencoder
---------------------------------------------

A masked autoencoder cuts an image into patches, hides a random 75% of them, and
reconstructs the hidden pixels. The encoder, a vision transformer, sees only the
visible patches; a light decoder receives their encodings plus a shared mask token at
every hidden position. The loss counts the hidden patches only:

.. math::

    \mathcal L = \frac{1}{|M|\, p^2} \sum_{i \in M} \|\hat x_i - x_i\|^2,
    \qquad |M| = \lfloor r N \rfloor.

Encoding a quarter of the patches makes pretraining about three times cheaper, and the
high ratio makes the task hard enough that the encoder learns features useful after
fine-tuning.

*Implementation:* :class:`~generativeaikit.autoencoders.systems.mae.MAE`,
:func:`~generativeaikit.autoencoders.systems.mae.patchify`,
:func:`~generativeaikit.autoencoders.systems.mae.random_masking` and
:func:`~generativeaikit.autoencoders.systems.mae.train_mae`, on 8x8 digits cut into 16 patches
with one-layer encoder and decoder. Fine-tuning and linear probing on ImageNet are not
reproduced; the example compares models trained at different mask ratios instead.

*References:* K. He, X. Chen, S. Xie, Y. Li, P. Dollár and R. Girshick, "Masked
autoencoders are scalable vision learners", *CVPR*, 2022, arXiv:2111.06377.

.. minigallery:: ../../examples/autoencoders/masked/plot_15_masked_autoencoder.py
