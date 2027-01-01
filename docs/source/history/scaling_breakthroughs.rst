Scaling laws: breakthroughs
===========================

.. include:: /_generated/nav/scaling.rst

.. epigraph::

   "The biggest lesson that can be read from 70 years of AI research is that general
   methods that leverage computation are ultimately the most effective, and by a large
   margin."
   -- Richard Sutton, *The Bitter Lesson*, 2019

A scaling law says how the loss of a model falls as it gets more data, more parameters or
more compute, usually as a power law towards a floor. The idea is older than deep
learning. Statistical physicists in the early 1990s computed learning curves of
perceptrons exactly, and Cortes and Vapnik's colleagues fitted power laws to them to
predict how a classifier would do on more data. Hestness and colleagues at Baidu showed
in 2017 that deep networks follow the same curves across tasks. Kaplan and colleagues at
OpenAI turned the curves into a recipe for spending compute in 2020. Chinchilla
corrected that recipe in 2022, and Porian and colleagues traced the disagreement to
bookkeeping in 2024. Alongside the laws came phenomena that seem to break them: double
descent, grokking, and "emergent" abilities that appear suddenly with scale. Schaeffer
and colleagues showed that much of the suddenness comes from the metric. Others asked why
the laws hold at all: Bahri and colleagues traced the exponents to the data, and Michaud
and colleagues built a smooth law out of sudden steps. Sorscher and colleagues showed that
choosing the data can beat the law. The latest entries move the question from training to
use: how to size a model that will be served for billions of tokens, how to spend compute
at test time, and how few bits the weights can be rounded to.

This chronology traces the ideas behind :mod:`generativeaikit.scaling`. Its theory entries are
exact or nearly exact: Gaussian teacher-student perceptrons, least-squares learning
curves, random-features regression and regression on power-law spectra. Its empirical
entries reproduce each paper's experiment in miniature, with NumPy character Transformers
of 300 to 100k parameters on Shakespeare, pixel strings and arithmetic, or with small
regressions trained on the spot. The Transformer sweeps run once in
``scripts/checkpoints/scaling.py``. Only their loss tables ship, as small checkpoints, so
every fit and plot in the gallery runs in seconds.

.. contents:: Timeline
   :local:
   :depth: 1

1992 -- Statistical mechanics of learning
-----------------------------------------

Seung, Sompolinsky and Tishby treated a perceptron learning from a teacher perceptron as
a physical system. In the limit of many inputs, its generalization error depends only on
the number of examples per weight, :math:`\alpha = P/N`. For Hebbian learning the
teacher-student overlap is exact,

.. math::

   R(\alpha) = \sqrt{\frac{2\alpha/\pi}{1 + 2\alpha/\pi}}, \qquad
   \varepsilon(\alpha) = \frac{\arccos R}{\pi} \sim \alpha^{-1/2},

and smarter learning rules reach :math:`\alpha^{-1}`. These were the first learning
curves derived as power laws in the amount of data.

*Implementation:* :func:`generativeaikit.scaling.systems.learning_curves.hebb_theory` gives the
exact curve. :func:`~generativeaikit.scaling.systems.learning_curves.teacher_student_curve`
measures Hebbian and perceptron students. The example fits both with
:func:`~generativeaikit.scaling.systems.fitting.fit_power_law`.

*References:* H. S. Seung, H. Sompolinsky and N. Tishby, "Statistical mechanics of
learning from examples", *Physical Review A* 45(8), 6056-6091 (1992),
`DOI <https://doi.org/10.1103/PhysRevA.45.6056>`__.

.. minigallery:: ../../examples/scaling/theory/plot_01_seung_sompolinsky_tishby.py

1993 -- Learning curves predict the asymptote
---------------------------------------------

Cortes, Jackel, Solla, Vapnik and Denker wanted to know how good a classifier would get
without training it on all the data. Training and test error approach the same asymptote
:math:`a` from opposite sides,

.. math::

   \varepsilon_{\mathrm{test}}(n) = a + \frac{b}{n^{\alpha}}, \qquad
   \varepsilon_{\mathrm{train}}(n) = a - \frac{c}{n^{\beta}},

so fitting both on small subsets predicts the large-data error and ranks models cheaply.

*Implementation:* :func:`generativeaikit.scaling.systems.learning_curves.least_squares_curve`
measures the two curves for noisy linear regression.
:func:`~generativeaikit.scaling.systems.learning_curves.fit_cortes` fits them jointly with a
shared asymptote.

*References:* C. Cortes, L. D. Jackel, S. A. Solla, V. Vapnik and J. S. Denker,
"Learning curves: asymptotic values and rate of convergence", *Advances in Neural
Information Processing Systems* 6, 327-334 (1993).

.. minigallery:: ../../examples/scaling/theory/plot_02_cortes.py

2017 -- Deep learning scaling is predictable
--------------------------------------------

Hestness and colleagues at Baidu trained translation, language, image and speech models
on growing slices of their data, retuning the model size at each slice. Every task
showed a small-data region, a power-law region and an irreducible floor:

.. math::

   L(U) = E + A\,U^{-\alpha}.

The exponent depended on the task (about 0.07 to 0.35), not on the architecture.

*Implementation:* :func:`generativeaikit.scaling.systems.fitting.fit_power_law` with
``irreducible=True`` fits the floor and the exponent jointly. The example uses the
``data`` checkpoint, the best of five run lengths for each slice of Shakespeare.

*References:* J. Hestness et al., "Deep learning scaling is predictable, empirically",
`arXiv:1712.00409 <https://arxiv.org/abs/1712.00409>`__.

.. minigallery:: ../../examples/scaling/laws/plot_03_hestness.py

2018 -- The gradient noise scale
--------------------------------

Doubling the batch size halves the number of training steps, but only up to a point. Sam
McCandlish, Jared Kaplan, Dario Amodei and colleagues at OpenAI predicted that point from
one statistic of the gradients, the noise scale

.. math:: B = \frac{\operatorname{tr} \Sigma}{|G|^2},

for the mean gradient :math:`G` and the covariance :math:`\Sigma` of the gradients of single
examples. Reaching a given loss takes :math:`S = S_{\min} (1 + B_\mathrm{crit} / B)` steps,
with the critical batch size :math:`B_\mathrm{crit}` close to the noise scale. Training there
costs twice the fewest steps and twice the fewest examples. The noise scale grows as the loss
falls, so later training can use larger batches. Kaplan's scaling laws for language models
use the critical batch size to set their training runs.

*Implementation:* :func:`generativeaikit.scaling.systems.batch_size.gradient_noise_scale` measures :math:`B` from single-example
gradients, :func:`generativeaikit.scaling.systems.batch_size.sgd_steps_to_target`
counts the steps of SGD on a linear regression, and
:func:`generativeaikit.scaling.systems.batch_size.fit_critical_batch` fits the law.

*References:* S. McCandlish, J. Kaplan, D. Amodei, OpenAI Dota Team, "An empirical model of
large-batch training", `arXiv:1812.06162 <https://arxiv.org/abs/1812.06162>`__ (2018).

.. minigallery:: ../../examples/scaling/compute/plot_22_gradient_noise_scale.py

2019 -- Double descent
----------------------

Belkin, Hsu, Ma and Mandal reconciled the classical U-shaped bias-variance curve with
huge networks that fit their training data and still generalize. Test error peaks at the
*interpolation threshold*, where the number of features :math:`p` equals the number of
examples :math:`n`, and falls again beyond it. There the minimum-norm interpolant

.. math::

   \hat w = \Phi^{+} y = \Phi^{\top}(\Phi\Phi^{\top})^{-1} y \quad (p > n)

grows smoother as :math:`p` grows.

*Implementation:* :func:`generativeaikit.scaling.systems.double_descent.random_features_curve`
fits random ReLU features by minimum-norm least squares across :math:`p`.

*References:* M. Belkin, D. Hsu, S. Ma and S. Mandal, "Reconciling modern
machine-learning practice and the classical bias-variance trade-off", *PNAS* 116(32),
15849-15854 (2019), `arXiv:1812.11118 <https://arxiv.org/abs/1812.11118>`__.

.. minigallery:: ../../examples/scaling/theory/plot_04_double_descent.py

2019 -- Predicting error across scales
--------------------------------------

Hestness had varied one resource at a time. Jonathan Rosenfeld, Amir Rosenfeld, Yonatan
Belinkov and Nir Shavit fitted model size :math:`m` and data :math:`n` together:

.. math:: \epsilon(m, n) = \epsilon_0 \left| \frac{u}{u - i\eta} \right|, \qquad
          u = n^{-\alpha} + b\, m^{-\beta} + c.

The error is that of random guessing, :math:`\epsilon_0`, when either resource is tiny, and a
sum of two power laws and a constant when both are large. The sum is the form that Chinchilla
would fit to language models three years later. Fitted to small models on small samples, it
predicted the error of much larger ones, on both image and language datasets.

*Implementation:* :func:`generativeaikit.scaling.systems.extrapolation.fit_constructive` fits the form. In
the gallery, 11 small Shakespeare runs predict 22 larger ones to 3% on average and 10% at
worst.

*References:* J. S. Rosenfeld, A. Rosenfeld, Y. Belinkov, N. Shavit, "A constructive prediction
of the generalization error across scales", *ICLR* 2020,
`arXiv:1909.12673 <https://arxiv.org/abs/1909.12673>`__ (2019).

.. minigallery:: ../../examples/scaling/laws/plot_19_constructive_prediction.py

2019 -- Deep double descent
---------------------------

Belkin's double descent was a property of model size. Preetum Nakkiran, Gal Kaplun, Yamini
Bansal, Tristan Yang, Boaz Barak and Ilya Sutskever found it in convolutional networks and
Transformers, and along two more axes. Test error can fall, rise and fall again during
training, so stopping early and training far longer are both better than stopping in between.
And since more data move the peak towards larger models, there are models that get worse when
trained on more data. All three effects appear where the training procedure can only just fit
its training set, which the authors call the critical regime, and label noise sharpens them.

*Implementation:* :func:`generativeaikit.scaling.systems.double_descent.epoch_wise_curve` solves gradient flow on
fast and slow features exactly. The fast ones fit noise before the slow ones are learned,
which gives the two descents.
:func:`generativeaikit.scaling.systems.double_descent.random_features_curve` with a fixed model and
growing data shows the other effect.

*References:* P. Nakkiran, G. Kaplun, Y. Bansal, T. Yang, B. Barak, I. Sutskever, "Deep double
descent: where bigger models and more data hurt", *J. Stat. Mech.* 2021(12), 124003 (2021),
`arXiv:1912.02292 <https://arxiv.org/abs/1912.02292>`__.

.. minigallery:: ../../examples/scaling/theory/plot_18_deep_double_descent.py

2020 -- Scaling laws for neural language models
-----------------------------------------------

Kaplan and colleagues at OpenAI measured Transformer language models over seven orders
of magnitude of non-embedding parameters :math:`N` and found smooth power laws in
:math:`N`, data :math:`D` and compute, with one formula for both limits:

.. math::

   L(N, D) = \left[\left(\frac{N_c}{N}\right)^{\alpha_N/\alpha_D}
             + \frac{D_c}{D}\right]^{\alpha_D}.

They concluded that compute should go mostly into parameters,
:math:`N_{\mathrm{opt}} \propto C^{0.73}`, which shaped GPT-3.

*Implementation:* :func:`generativeaikit.scaling.systems.fitting.fit_kaplan` fits the formula to
the ``isoflop`` checkpoint's 33 runs. :func:`~generativeaikit.scaling.systems.training.run_sweep`
and :func:`~generativeaikit.scaling.systems.training.isoflop_plan` produced them.

*References:* J. Kaplan et al., "Scaling laws for neural language models",
`arXiv:2001.08361 <https://arxiv.org/abs/2001.08361>`__.

.. minigallery:: ../../examples/scaling/laws/plot_05_kaplan.py

2020 -- Scaling from the data manifold
--------------------------------------

Sharma and Kaplan explained where the exponents come from. A network with :math:`N`
parameters that divides a data manifold of intrinsic dimension :math:`d` into pieces of
size :math:`N^{-1/d}` makes a piecewise-linear error of order :math:`N^{-2/d}`. The
squared loss then scales as

.. math::

   L(N) \propto N^{-4/d},

so lower-dimensional data gives steeper laws.

*Implementation:* :func:`generativeaikit.scaling.systems.manifold.manifold_data` embeds a smooth
:math:`d`-dimensional function. :func:`~generativeaikit.scaling.systems.manifold.two_nn_dimension`
estimates :math:`d`, and
:func:`~generativeaikit.scaling.systems.manifold.piecewise_linear_scaling` measures the
exponent.

*References:* U. Sharma and J. Kaplan, "Scaling laws from the data manifold dimension",
*Journal of Machine Learning Research* 23(9), 1-34 (2022),
`arXiv:2004.10802 <https://arxiv.org/abs/2004.10802>`__.

.. minigallery:: ../../examples/scaling/theory/plot_06_manifold.py

2020 -- Scaling laws across modalities
--------------------------------------

Henighan and colleagues found the same power laws for images, video, multimodal data and
mathematics, each with its own exponent and its own irreducible loss:

.. math::

   L_m(N) = E_m + \left(\frac{N_{0,m}}{N}\right)^{\alpha_m}.

The functional form carries over across domains; the constants do not.

*Implementation:* :func:`generativeaikit.scaling.systems.training.image_corpus` and
:func:`~generativeaikit.scaling.systems.training.math_corpus` build pixel and arithmetic strings
for the same models as :func:`~generativeaikit.scaling.systems.training.text_corpus`. The
``modalities`` checkpoint holds one size sweep per corpus.

*References:* T. Henighan et al., "Scaling laws for autoregressive generative modeling",
`arXiv:2010.14701 <https://arxiv.org/abs/2010.14701>`__.

.. minigallery:: ../../examples/scaling/laws/plot_07_henighan.py

2021 -- Explaining neural scaling laws
--------------------------------------

Why are losses power laws at all? Yasaman Bahri, Ethan Dyer, Jared Kaplan, Jaehoon Lee and
Utkarsh Sharma separated two reasons. In the *variance-limited* regime one resource is
plentiful, and the loss approaches its infinite limit as the inverse of that resource,
whatever the data: the remaining error is a random fluctuation that averages out. In the
*resolution-limited* regime a scarce resource decides how finely the target is resolved, and
the exponent depends on the data. For kernel regression it follows from the spectrum: if the
eigenvalues fall as :math:`i^{-1-\alpha}`, the loss falls as :math:`D^{-\alpha}` in data and
:math:`P^{-\alpha}` in width.

*Implementation:* :func:`generativeaikit.scaling.systems.explained.spectral_regression_loss` regresses on random
projections of inputs with a power-law spectrum. The gallery measures both regimes, in data
and in width.

*References:* Y. Bahri, E. Dyer, J. Kaplan, J. Lee, U. Sharma, "Explaining neural scaling laws",
*PNAS* 121(27), e2311878121 (2024), `arXiv:2102.06701 <https://arxiv.org/abs/2102.06701>`__
(2021).

.. minigallery:: ../../examples/scaling/theory/plot_17_explaining_scaling_laws.py

2021 -- Scaling laws for transfer
---------------------------------

Hernandez and colleagues measured pretraining in units of target data. If a fine-tuned
model reaches with :math:`D_F` tokens the loss that training from scratch needs
:math:`D_E` tokens for, pretraining transferred :math:`D_T = D_E - D_F` tokens, and

.. math::

   D_T = k\,D_F^{\alpha}\,N^{\beta}.

For English to Python they found :math:`\alpha \approx 0.18` and
:math:`\beta \approx 0.38`: pretraining is worth most when target data are scarce.

*Implementation:* :func:`generativeaikit.scaling.systems.allocation.effective_data_transferred`
inverts a scratch power law, and
:func:`~generativeaikit.scaling.systems.allocation.fit_transfer` fits the law.
:func:`~generativeaikit.scaling.systems.training.reversed_corpus` gives the target, Shakespeare
written backwards, in place of code.

*References:* D. Hernandez, J. Kaplan, T. Henighan and S. McCandlish, "Scaling laws for
transfer", `arXiv:2102.01293 <https://arxiv.org/abs/2102.01293>`__.

.. minigallery:: ../../examples/scaling/laws/plot_08_hernandez.py

2022 -- Scaling laws for routed models
--------------------------------------

A mixture of experts routes each input through a few of its parameters, so size and compute
are no longer tied together. Aidan Clark and colleagues at DeepMind trained routed language
models with three routing methods and fitted one law in the parameters :math:`N` that an input
uses and the number of experts :math:`E`:

.. math:: \log L = a \log N + b \log \hat E + c \log N \log \hat E + d,

where :math:`\hat E` saturates for large :math:`E`. Solving it for a dense model of equal loss
gives an *effective parameter count*, which puts routed and dense models on one line. The
interaction :math:`c` was positive in their fits, so routing helps large models less.

*Implementation:* :func:`generativeaikit.scaling.systems.routing.routed_regression_loss` trains nearest-centroid
mixtures of random-feature regressions, :func:`generativeaikit.scaling.systems.routing.fit_routed` fits
the law, and :class:`generativeaikit.scaling.core.base.RoutedFit` gives the effective parameters.

*References:* A. Clark et al., "Unified scaling laws for routed language models",
`arXiv:2202.01169 <https://arxiv.org/abs/2202.01169>`__ (2022).

.. minigallery:: ../../examples/scaling/laws/plot_23_routed_models.py

2022 -- Compute-optimal training (Chinchilla)
---------------------------------------------

Hoffmann and colleagues at DeepMind trained over 400 models and refitted the allocation
with three methods. All three gave :math:`a \approx 0.5`: parameters and tokens should
grow together, about 20 tokens per parameter. Their approach 3 fits

.. math::

   L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}, \qquad
   N_{\mathrm{opt}} \propto C^{\beta/(\alpha+\beta)}.

Chinchilla (70B parameters, 1.4T tokens) beat the four-times-larger Gopher at the same
compute.

*Implementation:* :func:`generativeaikit.scaling.systems.fitting.fit_isoflop` (approach 2),
:func:`~generativeaikit.scaling.systems.fitting.fit_chinchilla` (approach 3, Huber loss on
:math:`\log L`) and :func:`~generativeaikit.scaling.systems.fitting.bootstrap_chinchilla` for
percentile intervals.

*References:* J. Hoffmann et al., "Training compute-optimal large language models",
*Advances in Neural Information Processing Systems* 35 (2022),
`arXiv:2203.15556 <https://arxiv.org/abs/2203.15556>`__.

.. minigallery:: ../../examples/scaling/compute/plot_09_chinchilla.py

2022 -- Grokking
----------------

Power and colleagues trained small Transformers on modular arithmetic tables. Training
accuracy reached 100% early, but validation accuracy stayed at chance for thousands of
steps and then jumped to 100%. Weight decay was the strongest lever: it shrinks the
weights until the memorizing solution costs more than the general one,

.. math::

   \theta \leftarrow \theta - \eta\,\big(\nabla_\theta L + \lambda\,\theta\big).

Why the general solution wins belongs to :mod:`generativeaikit.interpretability`; here grokking
is a training-time phenomenon to measure.

*Implementation:* :func:`generativeaikit.scaling.systems.grokking.train_grokking` trains on
``datasets.modular_addition`` with and without weight decay. The ``grokking`` checkpoint
records the curves and weight norms, and
:meth:`~generativeaikit.scaling.core.base.GrokkingRun.first_step` finds the crossings.

*References:* A. Power, Y. Burda, H. Edwards, I. Babuschkin and V. Misra, "Grokking:
generalization beyond overfitting on small algorithmic datasets",
`arXiv:2201.02177 <https://arxiv.org/abs/2201.02177>`__.

.. minigallery:: ../../examples/scaling/phenomena/plot_10_grokking.py

2022 -- Emergent abilities
--------------------------

Wei and colleagues collected tasks where few-shot accuracy stayed near chance for small
models and rose sharply above some scale. They called the abilities *emergent*: not
predictable by extrapolating smaller models. The metric was usually exact match over the
:math:`L` answer tokens,

.. math::

   \mathrm{EM} = \frac{1}{M}\sum_{m=1}^{M}
   \prod_{\ell=1}^{L} \mathbf 1\big[\hat y_{m\ell} = y_{m\ell}\big].

*Implementation:* :func:`generativeaikit.scaling.systems.emergence.train_arithmetic` trains a size
sweep on two-digit addition. :func:`~generativeaikit.scaling.systems.emergence.score_answers`
stores per-token probabilities in the ``emergence`` checkpoint, and
:func:`~generativeaikit.scaling.systems.emergence.exact_match` scores them.

*References:* J. Wei et al., "Emergent abilities of large language models",
*Transactions on Machine Learning Research* (2022),
`arXiv:2206.07682 <https://arxiv.org/abs/2206.07682>`__.

.. minigallery:: ../../examples/scaling/phenomena/plot_11_wei.py

2022 -- Beating power laws with data pruning
--------------------------------------------

A power law with a small exponent is a poor bargain: a little less error for many times more
data. Ben Sorscher, Robert Geirhos, Shashank Shekhar, Surya Ganguli and Ari Morcos showed that
the bargain holds only for data taken at random. In a teacher-student perceptron, the setting of
the 1990s, they ranked examples by their distance to the boundary. Keeping the hard ones makes
the error fall faster than any power law, provided the kept fraction shrinks as the data grow.
With little data the easy examples are the better choice. They saw faster than power-law
scaling for ResNets on CIFAR-10 too, and the paper won an Outstanding Paper Award at NeurIPS.

*Implementation:* :func:`generativeaikit.scaling.systems.pruning.pruned_perceptron_error` trains a student
on the examples of largest or smallest margin. At 16 examples per dimension, the hardest tenth
gives a ninth of the error of random ones.

*References:* B. Sorscher, R. Geirhos, S. Shekhar, S. Ganguli, A. S. Morcos, "Beyond neural
scaling laws: beating power law scaling via data pruning", *NeurIPS* 35 (2022),
`arXiv:2206.14486 <https://arxiv.org/abs/2206.14486>`__.

.. minigallery:: ../../examples/scaling/theory/plot_20_data_pruning.py

2022 -- Broken neural scaling laws
----------------------------------

Some curves are not straight on logarithmic axes: fine-tuning curves bend, arithmetic stalls and
then improves, double descent turns back. Ethan Caballero, Kshitij Gupta, Irina Rish and David
Krueger joined power laws with smooth breaks:

.. math:: y = a + b\, x^{-c_0} \prod_{i=1}^{K}
          \left(1 + \left(\frac{x}{d_i}\right)^{1/f_i}\right)^{-c_i f_i}.

Break :math:`i` sits at :math:`d_i` and changes the exponent by :math:`-c_i` over a width set by
:math:`f_i`. The form fitted and extrapolated a wide range of vision and language curves better
than the alternatives they tried. It cannot foresee a break that the data do not yet show.

*Implementation:* :func:`generativeaikit.scaling.systems.broken.fit_broken_power_law` fits any number of breaks from
many random starts. Four breaks follow an epoch-wise double descent to within 1%.

*References:* E. Caballero, K. Gupta, I. Rish, D. Krueger, "Broken neural scaling laws",
*ICLR* 2023, `arXiv:2210.14891 <https://arxiv.org/abs/2210.14891>`__ (2022).

.. minigallery:: ../../examples/scaling/laws/plot_25_broken_scaling_laws.py

2023 -- The quantization model of scaling
-----------------------------------------

How can the loss fall smoothly if abilities appear suddenly? Eric Michaud, Ziming Liu, Uzay Girit
and Max Tegmark proposed that knowledge comes in discrete *quanta*, each either learned or not,
and learned in order of use. If the :math:`k`-th is needed with probability
:math:`p_k \propto k^{-1-\alpha}`, a model that has learned :math:`n` of them has the loss

.. math:: L(n) = \sum_{k > n} p_k \propto n^{-\alpha}.

The power law is then the sum of many sudden steps, and its exponent reflects how often skills
are used. In data the exponent is smaller, :math:`\alpha / (1 + \alpha)`, because a quantum has to
be seen several times to be learned. The authors also clustered the gradients of a small language
model to look for its quanta.

*Implementation:* :func:`generativeaikit.scaling.systems.quanta.quanta_loss` is the loss in capacity, and
:func:`generativeaikit.scaling.systems.quanta.learn_quanta` samples training sets and learns each
quantum once it has been seen often enough.

*References:* E. J. Michaud, Z. Liu, U. Girit, M. Tegmark, "The quantization model of neural
scaling", *NeurIPS* 36 (2023), `arXiv:2303.13506 <https://arxiv.org/abs/2303.13506>`__.

.. minigallery:: ../../examples/scaling/phenomena/plot_21_quantization_model.py

2023 -- Are emergent abilities a mirage?
----------------------------------------

Schaeffer, Miranda and Koyejo showed that the jumps come largely from the metric. If
per-token accuracy :math:`p(N)` improves smoothly, exact match on an :math:`L`-token
answer is roughly

.. math::

   \mathrm{EM}(N) \approx p(N)^{L},

which stays near zero and then shoots up. The same models scored by per-token accuracy or
log-likelihood improve smoothly.

*Implementation:* :func:`generativeaikit.scaling.systems.emergence.token_accuracy` and
:func:`~generativeaikit.scaling.systems.emergence.token_log_likelihood` rescore the same
``emergence`` checkpoint that the Wei example uses.

*References:* R. Schaeffer, B. Miranda and S. Koyejo, "Are emergent abilities of large
language models a mirage?", *Advances in Neural Information Processing Systems* 36
(2023), `arXiv:2304.15004 <https://arxiv.org/abs/2304.15004>`__.

.. minigallery:: ../../examples/scaling/phenomena/plot_12_schaeffer.py

2023 -- Scaling data-constrained language models
------------------------------------------------

Muennighoff and colleagues asked what repeated data is worth when unique text runs out.
Four epochs are almost as good as fresh data. Beyond that, the value of each repeat
decays, and the effective data saturate at :math:`U(1 + R^*)`:

.. math::

   D' = U + U R^{*}\left(1 - e^{-R/R^{*}}\right), \qquad R = D/U - 1.

*Implementation:* :func:`generativeaikit.scaling.systems.allocation.fit_repetition` fits
:math:`R^*` so that :math:`L(D')` follows the fresh-data law, using the ``data``
checkpoint's repeated runs. :meth:`~generativeaikit.scaling.core.base.RepetitionFit.effective_tokens`
evaluates :math:`D'`.

*References:* N. Muennighoff et al., "Scaling data-constrained language models",
*Advances in Neural Information Processing Systems* 36 (2023),
`arXiv:2305.16264 <https://arxiv.org/abs/2305.16264>`__.

.. minigallery:: ../../examples/scaling/compute/plot_13_muennighoff.py

2023 -- Accounting for inference
--------------------------------

Sardana and Frankle added serving cost to the Chinchilla problem. A model is trained once
but runs :math:`2N` FLOPs for each of its :math:`D_{\mathrm{inf}}` lifetime inference
tokens:

.. math::

   \min_{N, D}\; 6ND + 2N D_{\mathrm{inf}} \quad\text{s.t.}\quad L(N, D) = \ell.

With heavy demand the optimum is a smaller model trained far past 20 tokens per
parameter, as LLaMA-style models are.

*Implementation:* :func:`generativeaikit.scaling.systems.allocation.inference_optimal` solves for
:math:`D` on the loss constraint and minimizes the total over :math:`\log N` by
golden-section search, using a fitted
:class:`~generativeaikit.scaling.core.base.ChinchillaFit`.

*References:* N. Sardana and J. Frankle, "Beyond Chinchilla-optimal: accounting for
inference in language model scaling laws", *ICML* (2024),
`arXiv:2401.00448 <https://arxiv.org/abs/2401.00448>`__.

.. minigallery:: ../../examples/scaling/compute/plot_14_sardana_frankle.py

2024 -- Resolving the Kaplan-Chinchilla discrepancy
---------------------------------------------------

Porian and colleagues reproduced both exponents, 0.73 and 0.5, and found three causes for
the gap: the last layer's compute, which Kaplan's non-embedding count leaves out; an
overly long learning-rate warmup; and AdamW hyperparameters that were not retuned per
size. Counting the head changes the cost of a model with vocabulary :math:`V`:

.. math::

   C = 6\,(N + d_{\mathrm{model}} V)\,D .

At small scale the head is a large share of the model, so ignoring it steepens the
apparent exponent.

*Implementation:* :func:`generativeaikit.scaling.systems.fitting.fit_isoflop` with
``with_head=True``, and :func:`~generativeaikit.scaling.systems.fitting.fit_chinchilla` on
:math:`N + d_{\mathrm{model}}V` using ``Sweep.head_params``.

*References:* T. Porian, M. Wortsman, J. Jitsev, L. Schmidt and Y. Carmon, "Resolving
discrepancies in compute-optimal scaling of language models", *Advances in Neural
Information Processing Systems* 37 (2024),
`arXiv:2406.19146 <https://arxiv.org/abs/2406.19146>`__.

.. minigallery:: ../../examples/scaling/compute/plot_15_porian.py

2024 -- Scaling test-time compute
---------------------------------

Snell, Lee, Xu and Kumar compared spending inference compute on more samples with
spending it on a bigger model. Drawing :math:`k` answers and keeping the best by a
verifier, or the most common, can beat a model several times larger at equal FLOPs, on
problems the small model can already solve sometimes. The ceiling is coverage,

.. math::

   \mathrm{pass@}k = 1 - \binom{n - c}{k} \Big/ \binom{n}{k},

the chance that at least one of :math:`k` samples is right.

*Implementation:* :func:`generativeaikit.scaling.systems.test_time.sample_answers` draws answers
checked by ``datasets.verify``.
:func:`~generativeaikit.scaling.systems.test_time.pass_at_k`,
:func:`~generativeaikit.scaling.systems.test_time.majority_vote_accuracy` and
:func:`~generativeaikit.scaling.systems.test_time.best_of_n_accuracy` score them.

*References:* C. Snell, J. Lee, K. Xu and A. Kumar, "Scaling LLM test-time compute
optimally can be more effective than scaling model parameters", *ICLR* (2025),
`arXiv:2408.03314 <https://arxiv.org/abs/2408.03314>`__.

.. minigallery:: ../../examples/scaling/phenomena/plot_16_snell.py

2024 -- Scaling laws for precision
----------------------------------

Scaling laws count parameters, not bits. Tanishq Kumar and colleagues fitted the loss that a
model gains when its weights are rounded to :math:`P` bits after training:

.. math:: \delta = C\, \frac{D^{\gamma_D}}{N^{\gamma_N}}\, e^{-P / \gamma_\mathrm{post}}.

It falls exponentially with the bits and *grows* with the training tokens :math:`D`. A model
trained on more data keeps more in each weight and loses more when they are rounded, so past some
point more training gives a worse deployed model. For training itself at low precision, they
replaced :math:`N` in the Chinchilla law by an effective count, :math:`N (1 - e^{-P/\gamma})`.

*Implementation:* :func:`generativeaikit.scaling.systems.precision.quantization_degradation` rounds a trained
:class:`~generativeaikit.neural.TinyGPT` and measures the added loss, and
:func:`generativeaikit.scaling.systems.precision.fit_precision` fits the law. Every size of the
checkpointed Shakespeare models has a best run length at 3 bits. Unlike in the paper, larger
models are no more robust here: :math:`\gamma_N` comes out at zero.

*References:* T. Kumar, Z. Ankner, B. F. Spector, B. Bordelon, N. Muennighoff, M. Paul,
C. Pehlevan, C. Ré, A. Raghunathan, "Scaling laws for precision",
`arXiv:2411.04330 <https://arxiv.org/abs/2411.04330>`__ (2024).

.. minigallery:: ../../examples/scaling/laws/plot_24_scaling_laws_for_precision.py
