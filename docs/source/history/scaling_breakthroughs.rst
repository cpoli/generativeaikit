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
and colleagues showed that much of the suddenness comes from the metric. The latest
entries move the question from training to use: how to size a model that will be served
for billions of tokens, and how to spend compute at test time.

This chronology traces the ideas behind :mod:`generativeaikit.scaling`. Its theory entries are
exact or nearly exact: Gaussian teacher-student perceptrons, least-squares learning
curves and random-features regression. Its empirical entries reproduce each paper's
experiment in miniature, with NumPy character Transformers of 300 to 100k parameters on
Shakespeare, pixel strings and arithmetic. The sweeps run once in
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
