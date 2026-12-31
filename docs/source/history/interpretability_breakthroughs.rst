Interpretability: breakthroughs
===============================

.. include:: /_generated/nav/interpretability.rst

.. epigraph::

   "Mechanistic interpretability, the attempt to reverse engineer the detailed
   computations performed by transformers, similar to how a programmer might try to
   reverse engineer complicated binaries into human-readable source code."
   -- Elhage et al., 2021

Interpretability asks why a trained network gives the answer it gives. This page follows
two lines of work. The first explains a single *output*: it assigns credit for one
prediction to the input, through gradients (saliency, integrated gradients, Grad-CAM),
relevance passed back layer by layer (LRP, DeepLIFT),
perturbations (occlusion, LIME), cooperative game theory (SHAP) or human concepts
(TCAV), or to the training data (influence functions). It ends with two warnings that a
plausible heat map, attention included, is not always a faithful one.

The second line explains the *mechanism*. Activation maximization asks what a unit
responds to. Probes, with their control tasks, and the logit lens read what the
intermediate layers represent. The transformer-circuits framework and induction heads
read whole algorithms off the weights. Activation patching, causal tracing and ROME
find where a behaviour lives and rewrite it there, and causal abstraction tests whether a
network follows a given algorithm. Superposition explains why single
neurons are hard to read, and sparse autoencoders, transcoders and attribution graphs
undo it, so that a prompt's computation can be drawn as a graph of features.

Each entry links the code and a gallery example. The models are tiny: an MLP that
classifies 8x8 shape images, and transformers of one to three layers trained on
induction sequences, indirect-object prompts, 6x6 Othello and a table of 48 synthetic
facts. A small convolutional network, an equality network and a one-layer word model are
trained inside their examples in a few seconds. At that size the exact checks are possible: Kernel SHAP against the exact
Shapley values, completeness of integrated gradients, an SAE against the known feature
directions, an attribution graph that reproduces the model's logit to 1e-8. The
mechanisms the papers found in large models are not always the ones a tiny model
learns. Where they differ, the entries say so.

.. contents:: Timeline
   :local:
   :depth: 1

2009 -- Erhan, Bengio, Courville and Vincent's activation maximization
----------------------------------------------------------------------

Which input does a unit respond to most? Erhan and colleagues found it by gradient ascent
on the input itself, with the weights held fixed:

.. math::

    x^* = \arg\max_{x \in [0, 1]^d} \; a(x) - \lambda \sum_{i \sim j} (x_i - x_j)^2 .

They constrained the norm of :math:`x`. The penalty on differences between neighbouring
pixels shown here is one of the later regularizers. Olah, Mordvintsev and Schubert (2017)
showed that suppressing such high frequencies makes the images of large vision networks
readable. Without it, the search finds noise that excites the unit and resembles no data.

*Implementation:* :func:`~generativeaikit.interpretability.systems.visualization.maximize_activation` and
:func:`~generativeaikit.interpretability.systems.visualization.roughness` on the logits of
the 8x8 shape classifier. The optimized images excite each class at least twice as much as
the best of 3000 real images, but none looks like a clean drawing of its shape.

*References:* D. Erhan, Y. Bengio, A. Courville and P. Vincent, "Visualizing higher-layer
features of a deep network", Technical Report 1341, Université de Montréal, 2009. C. Olah,
A. Mordvintsev and L. Schubert, "Feature visualization", *Distill*, 2(11), 2017.

.. minigallery:: ../../examples/interpretability/features/plot_20_activation_maximization.py

2013 -- Simonyan, Vedaldi and Zisserman's saliency maps
-------------------------------------------------------

A class score :math:`S_c(x)` is locally linear in the image, so its gradient ranks the
pixels by how much a small change would move the score:

.. math::

    S_c(x) \approx w^\top x + b, \qquad w = \frac{\partial S_c}{\partial x}\Big|_{x_0},
    \qquad M_{ij} = \max_{\text{channel}} |w_{ij,\text{channel}}|.

One backward pass gives the map. The paper also maximized :math:`S_c(x) - \lambda
\lVert x \rVert^2` over the input to visualise what a class looks like to the network.

*Implementation:* :func:`~generativeaikit.interpretability.systems.attribution.saliency` and
:func:`~generativeaikit.interpretability.systems.attribution.input_gradient` on a ReLU MLP
:math:`192 \to 32 \to 4` that classifies the shape of 8x8 coloured images, not an
ImageNet ConvNet. The gradient is checked against finite differences.

*References:* K. Simonyan, A. Vedaldi and A. Zisserman, "Deep inside convolutional
networks: visualising image classification models and saliency maps", arXiv:1312.6034,
2013.

.. minigallery:: ../../examples/interpretability/attribution/plot_01_saliency.py

2014 -- Zeiler and Fergus's occlusion and the deconvnet
-------------------------------------------------------

Gradients are local. Occlusion measures the effect of removing a part outright: slide
a grey patch over the image and record the drop in the class score,

.. math::

    O_{ij} = S_c(x) - S_c\bigl(x \odot (1 - m_{ij}) + g\, m_{ij}\bigr),

where :math:`m_{ij}` is the patch at :math:`(i, j)`. The *deconvnet* maps a unit's
activation back to pixel space with the same weights, but passes the signal through a
ReLU on the way back instead of masking it by the forward pass.

*Implementation:* :func:`~generativeaikit.interpretability.systems.attribution.occlusion` and
:func:`~generativeaikit.interpretability.systems.attribution.deconvnet` on the same shape
classifier, with 16 patches per 8x8 image. Hiding the most salient patches lowers the
logit more than twice as much as hiding random ones.

*References:* M. D. Zeiler and R. Fergus, "Visualizing and understanding convolutional
networks", *ECCV*, 818--833, 2014.

.. minigallery:: ../../examples/interpretability/attribution/plot_02_occlusion_deconvnet.py

2015 -- Bach et al.'s layer-wise relevance propagation
------------------------------------------------------

A gradient says how a score would change. Bach and colleagues asked how the score is made
up, and sent it back through the network so that each layer passes on what it receives:

.. math::

    R_i = \sum_j \frac{a_i w_{ij}}{\sum_{i'} a_{i'} w_{i'j} + b_j}\, R_j,
    \qquad \sum_i R_i \approx f(x).

In a ReLU network this basic rule equals gradient times input, so it still misses a
saturated unit. DeepLIFT (Shrikumar, Greenside and Kundaje, 2017) propagates the difference
from a reference input instead, and its contributions add up to :math:`f(x) - f(x')`
exactly.

*Implementation:* :func:`~generativeaikit.interpretability.systems.relevance.lrp` with the
epsilon and positive-weight rules, and
:func:`~generativeaikit.interpretability.systems.relevance.deeplift` with the rescale rule, on the
shape classifier. Blackening the four most relevant pixels lowers the score more than three
times as much as blackening four random pixels of the shape.

*References:* S. Bach, A. Binder, G. Montavon, F. Klauschen, K.-R. Müller and W. Samek, "On
pixel-wise explanations for non-linear classifier decisions by layer-wise relevance
propagation", *PLOS ONE*, 10(7), e0130140, 2015. A. Shrikumar, P. Greenside and A. Kundaje,
"Learning important features through propagating activation differences", *ICML*,
3145--3153, 2017.

.. minigallery:: ../../examples/interpretability/attribution/plot_21_relevance_propagation.py

2016 -- Ribeiro, Singh and Guestrin's LIME
------------------------------------------

LIME explains one prediction by fitting an interpretable model near it. Sample binary
masks :math:`z` over superpixels, query the model on the masked inputs, and fit a
weighted linear model that is simple and locally faithful:

.. math::

    \xi(x) = \arg\min_{g \in G} \sum_z \pi_x(z)\,\bigl(f(h_x(z)) - g(z)\bigr)^2
    + \Omega(g),
    \qquad \pi_x(z) = \exp\!\bigl(-D(\mathbf 1, z)^2 / \sigma^2\bigr).

*Implementation:* :func:`~generativeaikit.interpretability.systems.surrogates.lime` with the
four quadrants of an 8x8 image as superpixels and a ridge surrogate. With only 16
coalitions the surrogate can be compared with the exact Shapley values of the same
game.

*References:* M. T. Ribeiro, S. Singh and C. Guestrin, "'Why should I trust you?':
explaining the predictions of any classifier", *KDD*, 1135--1144, 2016.

.. minigallery:: ../../examples/interpretability/attribution/plot_03_lime.py

2016 -- Alain and Bengio's linear classifier probes
---------------------------------------------------

To ask what a layer represents, freeze the network and train a linear classifier on
its activations :math:`h_\ell(x)`:

.. math::

    \hat y = \mathrm{softmax}(W h_\ell(x) + b), \qquad
    \min_{W, b}\; \mathbb E\bigl[-\log \hat y_{y}\bigr].

A property that a linear probe can read is linearly available to the next layer. The
probe's accuracy across layers shows where it becomes available. A probe can also read
what the network never uses, so accuracy shows presence, not use.

*Implementation:* :func:`~generativeaikit.interpretability.systems.probes.train_probe` and
:func:`~generativeaikit.interpretability.systems.probes.probe_accuracy` on the shape classifier's
pixels and hidden layer, probing the shape it was trained on and the colour it was not,
instead of the paper's Inception and MNIST models.

*References:* G. Alain and Y. Bengio, "Understanding intermediate layers using linear
classifier probes", arXiv:1610.01644, 2016.

.. minigallery:: ../../examples/interpretability/representations/plot_04_linear_probes.py

2017 -- Sundararajan, Taly and Yan's integrated gradients
---------------------------------------------------------

Gradients saturate: a pixel that matters can have zero gradient at the input.
Integrated gradients average the gradient along the straight path from a baseline
:math:`x'` to the input,

.. math::

    \mathrm{IG}_i(x) = (x_i - x'_i) \int_0^1
    \frac{\partial F\bigl(x' + \alpha (x - x')\bigr)}{\partial x_i}\, d\alpha,
    \qquad \sum_i \mathrm{IG}_i(x) = F(x) - F(x').

It is the unique path method that satisfies the paper's axioms of sensitivity,
implementation invariance, completeness and symmetry.

*Implementation:* :func:`~generativeaikit.interpretability.systems.attribution.integrated_gradients`
with a midpoint rule on the shape classifier and a black baseline. The completeness
error shrinks as the number of steps grows, and the example measures that.

*References:* M. Sundararajan, A. Taly and Q. Yan, "Axiomatic attribution for deep
networks", *ICML*, 3319--3328, 2017.

.. minigallery:: ../../examples/interpretability/attribution/plot_05_integrated_gradients.py

2017 -- Lundberg and Lee's SHAP
-------------------------------

Shapley (1953) gave the unique fair split of a coalition game's payoff among its
players: average each player's marginal contribution over every order of arrival,

.. math::

    \phi_i = \sum_{S \subseteq N \setminus \{i\}}
    \frac{|S|!\,(n - |S| - 1)!}{n!}\,\bigl(v(S \cup \{i\}) - v(S)\bigr).

Lundberg and Lee treated the features as players and the model output as the payoff.
They showed that a weighted linear regression with the *Shapley kernel*
:math:`\pi(S) = (n-1) / \bigl(\binom{n}{|S|} |S| (n - |S|)\bigr)` recovers the
:math:`\phi_i` (Kernel SHAP).

*Implementation:* :func:`~generativeaikit.interpretability.systems.surrogates.exact_shapley` and
:func:`~generativeaikit.interpretability.systems.surrogates.kernel_shap` with four image
quadrants as players. :math:`v(S)` is the class logit with the other quadrants blacked
out. Kernel SHAP on all 16 coalitions equals the exact values, and both satisfy
efficiency, :math:`\sum_i \phi_i = v(N) - v(\varnothing)`.

*References:* S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model
predictions", *NeurIPS*, 4765--4774, 2017; L. S. Shapley, "A value for n-person games",
*Contributions to the Theory of Games II*, 307--317, 1953.

.. minigallery:: ../../examples/interpretability/attribution/plot_06_shap.py

2017 -- Koh and Liang's influence functions
-------------------------------------------

A prediction can be explained by the data instead of the input: which training examples is
it owed to? Leaving out example :math:`i` and retraining would tell. The influence function,
introduced in robust statistics by Hampel (1974), estimates the change to first order,

.. math::

    \ell_{\mathrm{test}}(\theta_{-i}) - \ell_{\mathrm{test}}(\theta) \approx
    \frac{1}{n}\, \nabla \ell_{\mathrm{test}}^\top H^{-1} \nabla \ell_i ,

with :math:`H` the Hessian of the training loss. Koh and Liang made it practical for large
models with Hessian-vector products, and used it to find mislabelled examples.

*Implementation:* :func:`~generativeaikit.interpretability.systems.influence.influence_on_loss`,
:func:`~generativeaikit.interpretability.systems.influence.self_influence` and
:func:`~generativeaikit.interpretability.systems.influence.leave_one_out` for softmax
regression, where the Hessian is exact and every prediction can be checked by retraining.
The correlation with the truth is 0.99, though the changes are underestimated by about a
quarter. Self-influence finds wrong labels, but here no better than the training loss does.

*References:* P. W. Koh and P. Liang, "Understanding black-box predictions via influence
functions", *ICML*, 2017. F. R. Hampel, "The influence curve and its role in robust
estimation", *Journal of the American Statistical Association*, 69(346), 383--393, 1974.

.. minigallery:: ../../examples/interpretability/attribution/plot_22_influence_functions.py

2017 -- Selvaraju et al.'s Grad-CAM
-----------------------------------

The last convolutional layer still knows where things are and already responds to what they
are. Grad-CAM weights its channels :math:`A^k` by the average gradient of the class score:

.. math::

    \alpha_k = \frac{1}{Z} \sum_{ij} \frac{\partial y_c}{\partial A^k_{ij}},
    \qquad L_c = \mathrm{relu}\Bigl(\sum_k \alpha_k A^k\Bigr).

The class activation map of Zhou and colleagues (2016) needed a network that ends in average
pooling and one linear layer. Grad-CAM gives the same map there and applies to any
convolutional network.

*Implementation:* :func:`~generativeaikit.interpretability.systems.gradcam.grad_cam` on a small
convolutional network trained on single shapes. In scenes with two shapes, most of the map
falls on the side of the shape it is asked about in about 95% of cases.

*References:* R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh and D. Batra,
"Grad-CAM: Visual explanations from deep networks via gradient-based localization", *ICCV*,
618--626, 2017. B. Zhou, A. Khosla, A. Lapedriza, A. Oliva and A. Torralba, "Learning deep
features for discriminative localization", *CVPR*, 2921--2929, 2016.

.. minigallery:: ../../examples/interpretability/attribution/plot_23_grad_cam.py

2018 -- Kim et al.'s testing with concept activation vectors
------------------------------------------------------------

TCAV asks whether a human concept, given only by examples, matters to a class. A linear
classifier separates the layer-:math:`\ell` activations of concept examples from random
ones. Its normal is the *concept activation vector* :math:`v_C`. The score is the
fraction of class inputs whose logit increases along it:

.. math::

    S_{C,k}(x) = \nabla h_{k}\bigl(f_\ell(x)\bigr) \cdot v_C, \qquad
    \mathrm{TCAV}_{C,k} = \frac{|\{x \in X_k : S_{C,k}(x) > 0\}|}{|X_k|}.

The test is repeated against many random sets and compared with random-vs-random CAVs.

*Implementation:* :func:`~generativeaikit.interpretability.systems.concepts.concept_activation_vector`
and :func:`~generativeaikit.interpretability.systems.concepts.tcav` on the shape classifier's
hidden layer, with concepts built from shape images rather than photographs of
stripes. The spread of random-vs-random scores stands in for the paper's t-test.

*References:* B. Kim, M. Wattenberg, J. Gilmer, C. Cai, J. Wexler, F. Viegas and
R. Sayres, "Interpretability beyond feature attribution: quantitative testing with
concept activation vectors (TCAV)", *ICML*, 2668--2677, 2018.

.. minigallery:: ../../examples/interpretability/representations/plot_07_tcav.py

2018 -- Adebayo et al.'s sanity checks for saliency maps
--------------------------------------------------------

A saliency map can look right and say nothing about the model. Adebayo and colleagues
replaced the trained weights by random ones, from the output layer down, and compared the
maps by rank correlation:

.. math::

    \rho\bigl(|M(x; \theta)|, |M(x; \theta_{\mathrm{random}})|\bigr).

A map that explains what the network learned must change. The plain gradient and Grad-CAM
passed. Guided backpropagation did not: it acts partly as an edge detector.

*Implementation:* :func:`~generativeaikit.interpretability.systems.sanity.randomize_top_layers` and
:func:`~generativeaikit.interpretability.systems.sanity.rank_correlation` on a four-layer shape
classifier. The gradient's map is forgotten layer by layer. Gradient times input still
scores 0.98 with every weight random, because it shows the input. On the inked pixels alone
nothing is left. Guided backpropagation reacts more slowly than the gradient but, in this
small dense network, does change in the end.

*References:* J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt and B. Kim, "Sanity
checks for saliency maps", *NeurIPS*, 2018.

.. minigallery:: ../../examples/interpretability/attribution/plot_24_saliency_sanity_checks.py

2019 -- Jain and Wallace: attention is not explanation
------------------------------------------------------

If attention explained a prediction, it should agree with other importance measures,
and changing it should change the output. Jain and Wallace found that neither holds
reliably. Attention correlated weakly with gradient importance, and *adversarial*
attention distributions, far from the original, left the output almost unchanged:

.. math::

    \max_{\tilde\alpha}\; \mathrm{JSD}(\alpha, \tilde\alpha)
    \quad \text{s.t.} \quad |\hat y(\tilde\alpha) - \hat y(\alpha)| \le \epsilon .

*Implementation:* :func:`~generativeaikit.interpretability.systems.attention.train_attention_classifier`,
:func:`~generativeaikit.interpretability.systems.attention.kendall_tau`,
:func:`~generativeaikit.interpretability.systems.attention.permutation_change` and
:func:`~generativeaikit.interpretability.systems.attention.adversarial_attention` on a one-layer
additive-attention classifier of 12-token synthetic sequences instead of a BiLSTM on
text classification datasets.

*References:* S. Jain and B. C. Wallace, "Attention is not explanation", *NAACL*,
3543--3556, 2019.

.. minigallery:: ../../examples/interpretability/attribution/plot_08_attention_explanation.py

2019 -- Hewitt and Liang's control tasks for probes
---------------------------------------------------

A probe that reads a property with high accuracy may have learned the property itself.
Hewitt and Liang gave every word type a random label and trained the same probe on those.
Only memorizing the words can solve this control task, so

.. math::

    \text{selectivity} = \text{accuracy}_\text{property} - \text{accuracy}_\text{control}

measures how far the probe's success reflects the representation.

*Implementation:* :func:`~generativeaikit.interpretability.systems.control.probe_selectivity` on
the states of a small transformer trained on a language with four hidden word classes,
instead of ELMo and part-of-speech tags. Every probe reads the class perfectly. A probe with
64 hidden units also learns the random labels from the embeddings, so its selectivity there
is zero; the linear probe's is 0.54.

*References:* J. Hewitt and P. Liang, "Designing and interpreting probes with control tasks",
*EMNLP-IJCNLP*, 2733--2743, 2019.

.. minigallery:: ../../examples/interpretability/representations/plot_25_control_tasks.py

2020 -- nostalgebraist's logit lens
-----------------------------------

A transformer's residual stream lives in one space from the first layer to the last,
so the final unembedding can be applied at any layer to see what the model "would
predict" if it stopped there:

.. math::

    \text{logits}_\ell = \mathrm{LN}(h_\ell)\, W_U, \qquad
    \text{tuned: } \text{logits}_\ell = \mathrm{LN}(A_\ell h_\ell + b_\ell)\, W_U .

The logit lens is often biased in early layers. Belrose et al. (2023) trained one
affine *translator* per layer to minimise the KL divergence to the final output
(the tuned lens). Its predictions are smoother and more faithful.

*Implementation:* :func:`~generativeaikit.interpretability.systems.probes.logit_lens`,
:func:`~generativeaikit.interpretability.systems.probes.fit_tuned_lens` and
:func:`~generativeaikit.interpretability.systems.probes.tuned_lens` on the bundled 3-layer
Othello transformer, scored by whether the top move is legal, instead of GPT-2.

*References:* nostalgebraist, "interpreting GPT: the logit lens", LessWrong, 2020;
N. Belrose, Z. Furman, L. Smith, D. Halawi, I. Ostrovsky, L. McKinney, S. Biderman
and J. Steinhardt, "Eliciting latent predictions from transformers with the tuned
lens", arXiv:2303.08112, 2023.

.. minigallery:: ../../examples/interpretability/representations/plot_09_logit_lens.py

2021 -- Elhage et al.'s mathematical framework for transformer circuits
-----------------------------------------------------------------------

An attention-only transformer is a sum of paths through the residual stream. Each
head factors into a *QK circuit*, which decides where to attend, and an *OV circuit*,
which decides what to move:

.. math::

    W_E^\top W_Q^{h\top} W_K^h W_E \quad \text{(QK)}, \qquad
    W_U W_O^h W_V^h W_E \quad \text{(OV)}.

Heads in later layers *compose* with earlier ones through their queries, keys or
values, and the Frobenius-norm composition score measures how much. A head that
copies has an OV circuit with positive eigenvalues.

*Implementation:* :func:`~generativeaikit.interpretability.systems.circuits.qk_circuit`,
:func:`~generativeaikit.interpretability.systems.circuits.ov_circuit`,
:func:`~generativeaikit.interpretability.systems.circuits.copying_score` and
:func:`~generativeaikit.interpretability.systems.circuits.composition_scores` on the bundled
2-layer, 4-head attention-only transformer, with a randomly initialised copy as the
baseline for every score.

*References:* N. Elhage, N. Nanda, C. Olsson et al., "A mathematical framework for
transformer circuits", Transformer Circuits Thread, 2021.

.. minigallery:: ../../examples/interpretability/circuits/plot_10_circuits_framework.py

2021 -- Geiger et al.'s causal abstraction
------------------------------------------

Does a network that solves a task use the algorithm we have in mind? If a part
:math:`\Pi h` of its hidden state plays the role of a variable of the algorithm, then
copying that part from a source input into a base input,

.. math::

    h \leftarrow h_{\mathrm{base}} + \Pi\,(h_{\mathrm{source}} - h_{\mathrm{base}}),

must change the output exactly as changing the variable changes the algorithm. The share of
agreement is the interchange intervention accuracy. Later work trained networks to pass the
test (2022) and searched for the subspace :math:`\Pi` by gradient descent (2023).

*Implementation:* :func:`~generativeaikit.interpretability.systems.abstraction.interchange_accuracy`,
:func:`~generativeaikit.interpretability.systems.abstraction.align_subspace` and
:func:`~generativeaikit.interpretability.systems.abstraction.train_equality` on the task
:math:`(a = b) = (c = d)`, instead of the paper's language-inference models. The ordinary
network solves the task, yet no subspace found in its second hidden layer acts as
:math:`a = b`: accuracy stays below 0.7, against 0.53 for no swap. After interchange
training a single direction does, with accuracy 1.

*References:* A. Geiger, H. Lu, T. Icard and C. Potts, "Causal abstractions of neural
networks", *NeurIPS*, 2021. A. Geiger et al., "Inducing causal structure for interpretable
neural networks", *ICML*, 7324--7338, 2022. A. Geiger, Z. Wu, C. Potts, T. Icard and N. D.
Goodman, "Finding alignments between interpretable causal variables and distributed neural
representations", arXiv:2303.02536, 2023.

.. minigallery:: ../../examples/interpretability/circuits/plot_26_causal_abstraction.py

2022 -- Olsson et al.'s induction heads
---------------------------------------

An induction head completes ``[A][B] ... [A] -> [B]``. A previous-token head writes
"the token before me was A" into each position. The induction head's query, the
current A, then matches that key through K-composition and copies the B that
follows:

.. math::

    \text{induction score}_h = \frac{1}{|T|}\sum_{t \in T} A^h_{t,\, t - L + 1},

where :math:`L` is the length of the repeated block. Olsson et al. tied the heads'
formation to a sudden drop in loss and to in-context learning.

*Implementation:* :func:`~generativeaikit.interpretability.systems.circuits.induction_scores`,
:func:`~generativeaikit.interpretability.systems.circuits.previous_token_scores` on the same
2-layer model trained on :func:`~generativeaikit.interpretability.systems.tasks.repeated_tokens`.
One layer-0 previous-token head feeds three layer-1 induction heads, and the second
copy of a repeated block is predicted with over 75% accuracy against 1/16 by chance.

*References:* C. Olsson, N. Elhage, N. Nanda et al., "In-context learning and induction
heads", Transformer Circuits Thread, 2022.

.. minigallery:: ../../examples/interpretability/circuits/plot_11_induction_heads.py

2022 -- Meng et al.'s causal tracing and ROME
---------------------------------------------

Causal tracing locates a fact by corrupting the subject's embeddings with noise and
restoring one clean activation at a time. ROME then treats an MLP's output matrix as
a key-value memory and inserts a new fact with a rank-one update:

.. math::

    W' = W + \frac{(C^{-1} k_*)\,(v_* - W k_*)^\top}{(C^{-1} k_*)^\top k_*},
    \qquad C = \mathbb E[k k^\top].

In GPT-J the trace pointed to mid-layer MLPs at the subject's last token.

*Implementation:* :func:`~generativeaikit.interpretability.systems.patching.causal_trace`,
:func:`~generativeaikit.interpretability.systems.editing.mlp_keys` and
:func:`~generativeaikit.interpretability.systems.editing.rome_edit` on a 2-layer transformer
trained on 48 synthetic facts (:func:`~generativeaikit.interpretability.systems.tasks.facts`).
The tiny model recalls at the last token, after attention has moved the subject
there, so the edit works best at that site: 12 of 12 edits take there, against 7 of
12 at the subject.

*References:* K. Meng, D. Bau, A. Andonian and Y. Belinkov, "Locating and editing
factual associations in GPT", *NeurIPS*, 2022.

.. minigallery:: ../../examples/interpretability/circuits/plot_12_causal_tracing_rome.py

2022 -- Elhage et al.'s toy models of superposition
---------------------------------------------------

Compress :math:`n` sparse features into :math:`m < n` dimensions and read them back
through a ReLU. When the features are sparse, the model stores more of them than it
has dimensions, arranged in regular geometries:

.. math::

    x' = \mathrm{ReLU}(W^\top W x + b), \qquad
    D_i = \frac{\lVert W_i \rVert^2}{\sum_j (\hat W_i \cdot W_j)^2}.

The feature dimensionality :math:`D_i` jumps between discrete values as the sparsity
grows: 1/2 for antipodal pairs, 2/5 for a pentagon.

*Implementation:* :func:`~generativeaikit.interpretability.systems.superposition.train_toy_model`
and :func:`~generativeaikit.interpretability.systems.superposition.feature_dimensionality`.
Five features in two dimensions go from dense sharing, through antipodal pairs at
sparsity 0.7, to a regular pentagon from 0.9. A 20-feature, 5-dimensional model keeps
13 features.

*References:* N. Elhage, T. Hume, C. Olsson et al., "Toy models of superposition",
Transformer Circuits Thread, 2022.

.. minigallery:: ../../examples/interpretability/features/plot_13_superposition.py

2022 -- Wang et al.'s indirect-object circuit and activation patching
---------------------------------------------------------------------

In "When Mary and John went to the store, John gave a drink to", GPT-2 small predicts
Mary. Wang et al. found the circuit by *activation patching*: run a corrupted prompt,
copy in one activation from the clean run, and measure how much of the logit
difference comes back:

.. math::

    \text{effect}(a) = \frac{\mathrm{LD}(\text{corrupt};\, a \leftarrow a_\text{clean})
    - \mathrm{LD}(\text{corrupt})}{\mathrm{LD}(\text{clean}) - \mathrm{LD}(\text{corrupt})},
    \qquad \mathrm{LD} = \text{logit}_{IO} - \text{logit}_{S}.

They found 26 heads in seven classes, among them duplicate-token, S-inhibition and
name-mover heads.

*Implementation:* :func:`~generativeaikit.interpretability.systems.patching.patch_scan`,
:func:`~generativeaikit.interpretability.systems.patching.patch_heads` and
:func:`~generativeaikit.interpretability.systems.patching.logit_difference` on a 2-layer, 4-head
transformer trained on 14-token prompts over 8 names
(:func:`~generativeaikit.interpretability.systems.tasks.ioi_prompts`). The tiny model's circuit
is spread over several heads, and the patching scan finds where the information
moves rather than a set of named head classes.

*References:* K. Wang, A. Variengien, A. Conmy, B. Shlegeris and J. Steinhardt,
"Interpretability in the wild: a circuit for indirect object identification in GPT-2
small", arXiv:2211.00593, 2022.

.. minigallery:: ../../examples/interpretability/circuits/plot_14_ioi_patching.py

2022 -- Li et al.'s world model inside Othello-GPT
--------------------------------------------------

A transformer trained only to predict legal Othello moves, from move sequences alone,
learns a representation of the board. Li et al. read it with nonlinear probes and
showed that editing it changes the predicted moves. Nanda et al. (2023) then read it
*linearly*, once the board is coded as "mine" and "theirs" relative to the player to
move:

.. math::

    \hat b_{s} = \mathrm{softmax}(W_s h_\ell + c_s), \qquad
    b_s \in \{\text{empty}, \text{mine}, \text{theirs}\}.

*Implementation:* :func:`~generativeaikit.interpretability.systems.probes.train_probe` on the
residual streams (:func:`~generativeaikit.interpretability.systems.probes.residual_streams`) of
a 3-layer, width-32 transformer trained on 6x6 games
(:func:`~generativeaikit.interpretability.systems.tasks.othello_task`), not 8-layer Othello-GPT.
A randomly initialised copy is the control, since the embeddings already show which
squares were played. The trained model's world model is partial: occupancy decodes
with over 90% accuracy, but mine-versus-theirs barely beats the majority class.

*References:* K. Li, A. K. Hopkins, D. Bau, F. Viégas, H. Pfister and M. Wattenberg,
"Emergent world representations: exploring a sequence model trained on a synthetic
task", *ICLR*, 2023 (arXiv:2210.13382, 2022); N. Nanda, A. Lee and M. Wattenberg,
"Emergent linear representations in world models of self-supervised sequence models",
*BlackboxNLP*, 2023.

.. minigallery:: ../../examples/interpretability/representations/plot_15_othello_world_model.py

2023 -- Nanda et al.'s progress measures for grokking
-----------------------------------------------------

A network trained on modular addition first memorizes and much later generalizes
(*grokking*, Power et al. 2022). Nanda et al. reverse-engineered the solution: the
embeddings use a few key frequencies :math:`w_k = 2\pi k / p`, and the logits are a
sum of cosines,

.. math::

    \text{logit}(c \mid a, b) \approx \sum_{k \in K} \alpha_k
    \cos\bigl(w_k (a + b - c)\bigr).

The *restricted loss* (only the key frequencies kept) and the *excluded loss* (key
frequencies removed) are progress measures. They change smoothly long before test
accuracy jumps.

*Implementation:* :func:`~generativeaikit.interpretability.systems.grokking.train_grokking`,
:func:`~generativeaikit.interpretability.systems.grokking.fourier_norms`,
:func:`~generativeaikit.interpretability.systems.grokking.key_frequencies`,
:func:`~generativeaikit.interpretability.systems.grokking.restricted_logits` and
:func:`~generativeaikit.interpretability.systems.grokking.excluded_logits` on a 7k-parameter
MLP with :math:`p = 31`, instead of the paper's one-layer transformer with
:math:`p = 113`.

*References:* N. Nanda, L. Chan, T. Lieberum, J. Smith and J. Steinhardt, "Progress
measures for grokking via mechanistic interpretability", *ICLR*, 2023; A. Power,
Y. Burda, H. Edwards, I. Babuschkin and V. Misra, "Grokking: generalization beyond
overfitting on small algorithmic datasets", arXiv:2201.02177, 2022.

.. minigallery:: ../../examples/interpretability/circuits/plot_16_grokking.py

2023 -- Bricken et al. and Cunningham et al.'s sparse autoencoders
------------------------------------------------------------------

If features are in superposition, an overcomplete dictionary with sparse codes can
pull them apart. A sparse autoencoder trained on activations :math:`h` minimises

.. math::

    \lVert h - f W_\text{dec} - b_\text{dec} \rVert^2 + \lambda \lVert f \rVert_1,
    \qquad f = \mathrm{ReLU}(h W_\text{enc} + b_\text{enc}),

with unit-norm decoder rows. Its latents were far more monosemantic than neurons in a
one-layer transformer (Bricken et al.) and in Pythia (Cunningham et al.).

*Implementation:* :func:`~generativeaikit.interpretability.systems.dictionaries.train_dictionary`,
:func:`~generativeaikit.interpretability.systems.dictionaries.dictionary_stats` and
:func:`~generativeaikit.interpretability.systems.dictionaries.max_cosine` on the hidden states of
the 20-feature superposition model, whose true features are known. A 16-latent SAE
recovers all 13 represented features with cosine above 0.99. With a weak penalty it
reconstructs better but recovers only one.

*References:* T. Bricken, A. Templeton, J. Batson et al., "Towards monosemanticity:
decomposing language models with dictionary learning", Transformer Circuits Thread,
2023; H. Cunningham, A. Ewart, L. Riggs, R. Huben and L. Sharkey, "Sparse autoencoders
find highly interpretable features in language models", arXiv:2309.08600, 2023.

.. minigallery:: ../../examples/interpretability/features/plot_17_saes.py

2023 -- Turner et al. and Zou et al.'s steering vectors
-------------------------------------------------------

Concepts often lie along directions of the residual stream, so adding a direction
steers the model. Turner et al. took it from one contrast pair (activation addition),
and Zou et al. from the top principal direction of many differences (representation
engineering), which also *reads* the concept:

.. math::

    v = h_\ell(x^+) - h_\ell(x^-), \qquad
    h_\ell \leftarrow h_\ell + \alpha v, \qquad
    \text{read}(x) = h_\ell(x) \cdot \hat v .

*Implementation:* :func:`~generativeaikit.interpretability.systems.editing.steering_vector`,
:func:`~generativeaikit.interpretability.systems.editing.reading_vector` and
:func:`~generativeaikit.interpretability.systems.editing.add_vector_hook` on the IOI
transformer, with the indirect object's name as the concept, instead of sentiment or
honesty in a large chat model.

*References:* A. M. Turner, L. Thiergart, G. Leech, D. Udell, J. J. Vazquez,
U. Mini and M. MacDiarmid, "Steering language models with activation engineering",
arXiv:2308.10248, 2023; A. Zou, L. Phan, S. Chen et al., "Representation engineering:
a top-down approach to AI transparency", arXiv:2310.01405, 2023.

.. minigallery:: ../../examples/interpretability/representations/plot_18_steering_vectors.py

2025 -- Ameisen et al.'s attribution graphs from transcoders
------------------------------------------------------------

A *transcoder* is a sparse dictionary trained to map an MLP's input to its output.
Replace each MLP with one, freeze the attention patterns and normalisation scales for
one prompt, and add each transcoder's error as a constant. The resulting *replacement
model* reproduces the prompt's output exactly and is linear in its leaves. Each node's
value then splits into edges, and influence sums over paths:

.. math::

    v_\text{node} = v_\text{node}(\mathbf 0) + \sum_{s}
    \frac{\partial v_\text{node}}{\partial a_s}\, a_s,
    \qquad
    \text{influence} = \bigl[(I - \hat A)^{-1} - I\bigr]_{\text{logit}} .

Pruned by influence, the graph is a readable picture of the computation on that
prompt.

*Implementation:* :func:`~generativeaikit.interpretability.systems.dictionaries.attribution_graph`
and :func:`~generativeaikit.interpretability.systems.dictionaries.graph_influence` with two
64-latent per-layer transcoders on the facts transformer. The paper uses
cross-layer transcoders on Claude 3.5 Haiku. The graph's logit equals the model's to
1e-8, and a fact's subject features are shared with the same subject's other fact.

*References:* E. Ameisen, J. Lindsey, A. Pearce et al., "Circuit tracing: revealing
computational graphs in language models", Transformer Circuits Thread, 2025.

.. minigallery:: ../../examples/interpretability/features/plot_19_attribution_graphs.py
