Efficiency: breakthroughs
=========================

.. include:: /_generated/nav/efficiency.rst

.. epigraph::

   "By removing unimportant weights from a network, several improvements can be expected:
   better generalization, fewer training examples required, and improved speed of
   learning and/or classification."
   -- Yann LeCun, John Denker and Sara Solla, *Optimal Brain Damage*, 1989

A trained network is larger than the function it computes needs, and every efficiency
method is a way of exploiting that slack. Five lines of work run through this page.
*Pruning* removes weights: LeCun's second-order saliency (1989) and Hassibi's Optimal Brain
Surgeon (1993) chose which, Han's deep compression (2015) chained pruning with weight
sharing and Huffman coding, Frankle and Carbin's lottery tickets (2019) showed the sparse
network could have been trained from the start, and SparseGPT (2023) brought one-shot OBS to
large models. *Quantization* stores fewer bits: integer-only inference (2018), LLM.int8()'s
outlier split (2022), GPTQ's Hessian-aware rounding (2022), AWQ's activation-aware scaling
(2023), and finally BitNet b1.58 (2024), which trains ternary weights from scratch.
*Distillation* moves a function into a smaller model, from Bucila's MUNGE pseudo-data (2006)
to Hinton's temperature-softened targets (2015). *Conditional computation* routes each input
to a few experts, from Jacobs' adaptive mixtures (1991) to the noisy top-k gate (2017) and the
Switch Transformer (2021). *Adaptation and serving* cut the cost of using a model: LoRA (2021)
and QLoRA (2023) train only a low-rank update, the online softmax (2018) and FlashAttention
(2022) compute attention without materializing it, H2O (2023) evicts cache entries, and
PagedAttention (2023) allocates the KV cache in pages.

This chronology traces the ideas behind :mod:`generativeaikit.efficiency`. Everything runs on tiny
models: a character-level :class:`~generativeaikit.neural.TinyGPT` on the bundled Shakespeare corpus
(with a checkpoint), small MLPs on synthetic points and seven-segment digits, and simulated
memory hierarchies and request traces. Each example measures the method against a baseline
(perplexity, layer error, accuracy, memory traffic or throughput) and checks the mechanism
against a closed form or a brute-force computation. Wall-clock speed-ups on real hardware
are not reproduced; the counts that cause them are.

.. contents:: Timeline
   :local:
   :depth: 1

1989 -- Optimal Brain Damage
----------------------------

LeCun, Denker and Solla ranked weights by the increase in loss their removal causes, using a
second-order Taylor expansion around a minimum with a diagonal Hessian:

.. math::

   \delta L \approx \tfrac12 \sum_i h_{ii}\, \delta w_i^2, \qquad
   s_i = \tfrac12 h_{ii} w_i^2 .

Weights with the smallest saliency :math:`s_i` are deleted. At a minimum the gradient term
vanishes, and the diagonal approximation ignores how removing one weight changes the cost of
removing another.

*Implementation:* :func:`generativeaikit.efficiency.systems.pruning.obd_prune` computes the diagonal
from a layer's calibration inputs (the Gauss-Newton Hessian of the layer's squared error) and
:func:`~generativeaikit.efficiency.systems.pruning.magnitude_prune` is the baseline. The example prunes
every linear layer of the TinyGPT checkpoint and checks that with orthogonal inputs, where
the diagonal Hessian is exact, the layer error equals the summed saliencies. The paper
retrains after pruning; that is left as the exercise.

*References:* Y. LeCun, J. S. Denker and S. A. Solla, "Optimal Brain Damage", *Advances in
Neural Information Processing Systems* 2 (1989),
`NeurIPS <https://papers.nips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Abstract.html>`__.

.. minigallery:: ../../examples/efficiency/pruning/plot_01_optimal_brain_damage.py

1991 -- Adaptive mixtures of local experts
------------------------------------------

Jacobs, Jordan, Nowlan and Hinton trained several expert networks and a softmax gate that
picks among them. Their competitive loss is the negative log-likelihood of a mixture of
Gaussians, so each expert is pulled towards the cases it already explains best:

.. math::

   E = -\log \sum_i g_i\, e^{-\frac12 \lVert d - o_i \rVert^2}, \qquad
   \frac{\partial E}{\partial o_i} = -h_i\,(d - o_i) .

The posterior responsibility :math:`h_i` replaces the gate in the expert's gradient, which is
what makes the experts specialize rather than cooperate.

*Implementation:* :class:`generativeaikit.efficiency.systems.moe.MixtureOfExperts` has linear experts
and a linear softmax gate. The example fits a piecewise-linear target with a jump, where each
region ends up owned by one expert, and checks the bias gradients against
:math:`h_i (o_i - d)/N`.

*References:* R. A. Jacobs, M. I. Jordan, S. J. Nowlan and G. E. Hinton, "Adaptive mixtures
of local experts", *Neural Computation* 3(1), 79-87 (1991),
`DOI <https://doi.org/10.1162/neco.1991.3.1.79>`__.

.. minigallery:: ../../examples/efficiency/experts/plot_02_jacobs_moe.py

1993 -- Optimal Brain Surgeon
-----------------------------

Hassibi and Stork kept the full Hessian. Removing weight :math:`q` is a constrained
minimization whose solution also updates every other weight to compensate:

.. math::

   L_q = \frac{w_q^2}{2\,[H^{-1}]_{qq}}, \qquad
   \delta w = -\frac{w_q}{[H^{-1}]_{qq}}\, H^{-1} e_q .

After each removal the inverse Hessian is updated by a rank-one downdate, so a sequence of
removals costs one inverse.

*Implementation:* :func:`generativeaikit.efficiency.systems.pruning.obs_prune` applies OBS to each
output row of a linear layer, with the layer Hessian :math:`X^\top X` from
:func:`~generativeaikit.efficiency.utils.modules.record_inputs`. The example compares layer error and
perplexity with OBD and magnitude pruning, and checks one step against a brute-force
least-squares refit.

*References:* B. Hassibi and D. G. Stork, "Second order derivatives for network pruning:
Optimal Brain Surgeon", *Advances in Neural Information Processing Systems* 5 (1993),
`NeurIPS <https://papers.nips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html>`__.

.. minigallery:: ../../examples/efficiency/pruning/plot_03_optimal_brain_surgeon.py

2006 -- Model compression with MUNGE
------------------------------------

Bucila, Caruana and Niculescu-Mizil compressed an ensemble into one small network by labelling
a large synthetic transfer set with the ensemble. MUNGE makes the transfer set: for each
example :math:`e` and its nearest neighbour :math:`e'`, each attribute is, with probability
:math:`p`, resampled around the neighbour's value:

.. math::

   e_a \leftarrow \mathcal N\!\big(e'_a,\ |e_a - e'_a| / s\big), \qquad
   e'_a \leftarrow \mathcal N\!\big(e_a,\ |e_a - e'_a| / s\big) .

The pseudo-data stays near the data manifold, where the student needs to match the teacher.

*Implementation:* :func:`generativeaikit.efficiency.systems.distillation.munge` handles continuous
attributes only. The example distils a five-MLP ensemble on moons lifted to ten dimensions
into a 210-parameter MLP and compares fidelity with training on the hard labels and on
uniform pseudo-data.

*References:* C. Bucila, R. Caruana and A. Niculescu-Mizil, "Model compression", *Proc. 12th
ACM SIGKDD* (2006), `DOI <https://doi.org/10.1145/1150402.1150464>`__.

.. minigallery:: ../../examples/efficiency/distillation/plot_04_munge.py

2015 -- Distilling the knowledge in a neural network
----------------------------------------------------

Hinton, Vinyals and Dean trained the student on the teacher's probabilities softened by a
temperature :math:`T`, so that the small probabilities of wrong classes, the "dark
knowledge", carry information:

.. math::

   q_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}, \qquad
   \frac{\partial C}{\partial z_i} = \frac1T (q_i - p_i)
   \ \xrightarrow{T \to \infty}\ \frac{z_i - v_i}{K T^2} .

At high temperature distillation becomes logit matching; the loss is multiplied by
:math:`T^2` to keep the gradient scale.

*Implementation:* :func:`generativeaikit.efficiency.systems.distillation.distillation_loss` with
:func:`~generativeaikit.efficiency.systems.distillation.soft_targets`. The example repeats the
paper's omitted-digit experiment on seven-segment digits: a student that never sees a 3 still
ranks 3 highly on test 3s when distilled at high temperature.

*References:* G. Hinton, O. Vinyals and J. Dean, "Distilling the knowledge in a neural
network", NIPS Deep Learning Workshop (2015), `arXiv:1503.02531
<https://arxiv.org/abs/1503.02531>`__.

.. minigallery:: ../../examples/efficiency/distillation/plot_05_knowledge_distillation.py

2015 -- Deep compression
------------------------

Han, Mao and Dally chained three steps: magnitude pruning, weight sharing by k-means on the
surviving weights, and Huffman coding of the cluster indices. The storage of a layer with
:math:`n` surviving weights in :math:`k` clusters becomes

.. math::

   n \bar\ell + k b, \qquad \bar\ell = \sum_c p_c\, \ell_c \ \ge\ H(p) ,

with :math:`\ell_c` the Huffman code lengths and :math:`b` the bits of a centroid.

*Implementation:* :func:`generativeaikit.efficiency.systems.pruning.kmeans_share` and
:func:`~generativeaikit.efficiency.systems.pruning.huffman_lengths`, combined over the model by
:func:`~generativeaikit.efficiency.systems.model.compress_model`. The example measures the bits per
weight and perplexity of each stage on the TinyGPT checkpoint and checks the Huffman lengths
against the entropy bound.

*References:* S. Han, H. Mao and W. J. Dally, "Deep compression: compressing deep neural
networks with pruning, trained quantization and Huffman coding", ICLR 2016, `arXiv:1510.00149
<https://arxiv.org/abs/1510.00149>`__.

.. minigallery:: ../../examples/efficiency/pruning/plot_06_deep_compression.py

2017 -- Sparsely-gated mixture of experts
-----------------------------------------

Shazeer and colleagues made the gate sparse: add trainable Gaussian noise to the router's
logits, keep the top :math:`k`, and normalize over those, so only :math:`k` experts run per
token. An importance loss keeps the experts in use:

.. math::

   G(x) = \operatorname{softmax}\!\big(\operatorname{TopK}(x W_g + \epsilon \odot
   \operatorname{softplus}(x W_n),\ k)\big), \qquad
   L_{\text{imp}} = \operatorname{CV}\Big(\sum_x G(x)\Big)^2 .

*Implementation:* :class:`generativeaikit.efficiency.systems.moe.MoELayer` with ``noise=True`` and
:func:`~generativeaikit.efficiency.systems.moe.importance_loss`. The example trains on clustered
inputs with and without balancing, counts dead experts, and checks the sparse dispatch
against the dense top-2 mixture.

*References:* N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton and J. Dean,
"Outrageously large neural networks: the sparsely-gated mixture-of-experts layer", ICLR 2017,
`arXiv:1701.06538 <https://arxiv.org/abs/1701.06538>`__.

.. minigallery:: ../../examples/efficiency/experts/plot_07_noisy_top_k.py

2018 -- Integer-only inference
------------------------------

Jacob and colleagues quantized weights and activations to 8-bit integers with an affine map
:math:`r = S(q - Z)` and showed that a matrix product needs only integer arithmetic plus one
fixed-point rescale:

.. math::

   q_3 = Z_3 + M \sum_j (q_{1,j} - Z_1)(q_{2,j} - Z_2), \qquad
   M = \frac{S_1 S_2}{S_3} = 2^{-n} M_0 .

The real multiplier :math:`M` is stored as an integer :math:`M_0` and a shift.

*Implementation:* :func:`generativeaikit.efficiency.systems.quantization.zeropoint_quantize`,
:func:`~generativeaikit.efficiency.systems.quantization.quantize_multiplier` and
:func:`~generativeaikit.efficiency.systems.quantization.integer_matmul`. The example quantizes the
TinyGPT weights per tensor and per channel and checks the integer product against the float
product of the dequantized operands. Activation quantization is the exercise.

*References:* B. Jacob et al., "Quantization and training of neural networks for efficient
integer-arithmetic-only inference", CVPR 2018, `arXiv:1712.05877
<https://arxiv.org/abs/1712.05877>`__.

.. minigallery:: ../../examples/efficiency/quantization/plot_08_integer_quantization.py

2018 -- Online normalizer for softmax
-------------------------------------

Milakov and Gimelshein computed the safe softmax's maximum and normalizer in a single pass,
rescaling the running sum whenever the maximum grows:

.. math::

   m_j = \max(m_{j-1}, x_j), \qquad d_j = d_{j-1}\, e^{m_{j-1} - m_j} + e^{x_j - m_j} .

The same rule merges the statistics of two chunks, an associative operation that lets the
softmax be computed blockwise.

*Implementation:* :func:`generativeaikit.efficiency.systems.flash.online_softmax` and
:func:`~generativeaikit.efficiency.systems.flash.merge_softmax_stats`. The example counts memory
accesses per element and checks that merging random chunks in random orders reproduces the
one-pass result.

*References:* M. Milakov and N. Gimelshein, "Online normalizer calculation for softmax"
(2018), `arXiv:1805.02867 <https://arxiv.org/abs/1805.02867>`__.

.. minigallery:: ../../examples/efficiency/attention/plot_09_online_softmax.py

2019 -- The lottery ticket hypothesis
-------------------------------------

Frankle and Carbin found that iterative magnitude pruning, followed by *rewinding* the
surviving weights to their initial values, yields sparse subnetworks that train as well as
the dense network. A winning ticket is the mask together with the initialization:

.. math::

   \theta_0 \xrightarrow{\text{train}} \theta_T, \qquad
   m = \operatorname{top}_p |\theta_T|, \qquad
   m \odot \theta_0 \xrightarrow{\text{train}} \text{accuracy} \ge \text{dense} .

The same mask with a fresh random initialization does not train as well.

*Implementation:* :func:`generativeaikit.efficiency.systems.lottery.find_ticket` with
:func:`~generativeaikit.efficiency.systems.lottery.magnitude_masks` and
:class:`~generativeaikit.efficiency.systems.lottery.MaskedOptimizer`. The example runs iterative
pruning on a small MLP and compares the ticket with a random reinitialization and a random
mask at each density.

*References:* J. Frankle and M. Carbin, "The lottery ticket hypothesis: finding sparse,
trainable neural networks", ICLR 2019, `arXiv:1803.03635 <https://arxiv.org/abs/1803.03635>`__.

.. minigallery:: ../../examples/efficiency/pruning/plot_10_lottery_ticket.py

2021 -- LoRA
------------

Hu and colleagues froze the pretrained weights and trained only a low-rank update, on the
hypothesis that fine-tuning changes have low intrinsic rank:

.. math::

   h = x W_0 + \frac{\alpha}{r}\, x A B, \qquad
   A \in \mathbb R^{d \times r},\ B \in \mathbb R^{r \times k},\ B_0 = 0 .

The update can be merged into :math:`W_0` after training, so inference costs nothing extra.

*Implementation:* :class:`generativeaikit.efficiency.systems.lora.LoRALinear`,
:func:`~generativeaikit.efficiency.systems.lora.apply_lora` and
:func:`~generativeaikit.efficiency.systems.lora.merge_lora`. The example adapts the TinyGPT checkpoint
to upper-case Shakespeare at ranks 1 to 8, compares with full fine-tuning, and checks that the
merged model has the same outputs and each update has rank :math:`r`.

*References:* E. J. Hu et al., "LoRA: low-rank adaptation of large language models", ICLR
2022, `arXiv:2106.09685 <https://arxiv.org/abs/2106.09685>`__.

.. minigallery:: ../../examples/efficiency/adaptation/plot_11_lora.py

2021 -- Switch Transformers
---------------------------

Fedus, Zoph and Shazeer routed each token to a single expert (:math:`k = 1`), capped each
expert at a capacity, and replaced the importance loss with a differentiable load-balancing
loss:

.. math::

   C = \Big\lceil c\, \frac{N}{E} \Big\rceil, \qquad
   L_{\text{aux}} = E \sum_{i=1}^{E} f_i P_i ,

with :math:`f_i` the fraction of tokens dispatched to expert :math:`i` and :math:`P_i` its
mean router probability. Tokens beyond capacity are dropped and pass through the residual.

*Implementation:* :class:`generativeaikit.efficiency.systems.moe.MoELayer` with ``k=1`` and
``capacity_factor``, and :func:`~generativeaikit.efficiency.systems.moe.load_balancing_loss`. The
example sweeps the capacity factor with and without the auxiliary loss and checks routing,
drops and the loss against a hand-built first-come-first-served dispatch.

*References:* W. Fedus, B. Zoph and N. Shazeer, "Switch Transformers: scaling to trillion
parameter models with simple and efficient sparsity", *JMLR* 23 (2022), `arXiv:2101.03961
<https://arxiv.org/abs/2101.03961>`__.

.. minigallery:: ../../examples/efficiency/experts/plot_12_switch.py

2022 -- LLM.int8()
------------------

Dettmers and colleagues found that large transformers develop a few hidden features with
huge magnitudes, which ruin absmax 8-bit quantization. They split the product: the outlier
columns run in floating point, the rest in int8 with vector-wise scales:

.. math::

   X W = \sum_{j \in O} X_{:,j} W_{j,:}
   + s_X s_W^\top \odot \sum_{j \notin O} \hat X_{:,j} \hat W_{j,:}, \qquad
   O = \{ j : \max_i |X_{ij}| \ge c \} .

*Implementation:* :func:`generativeaikit.efficiency.systems.quantization.llm_int8_matmul` and
:func:`~generativeaikit.efficiency.systems.quantization.absmax_quantize`. The example plants
outlier features of growing size in the TinyGPT (rescaling the weights so the function is
unchanged) and compares perplexity under vector-wise int8 and the decomposition.

*References:* T. Dettmers, M. Lewis, Y. Belkada and L. Zettlemoyer, "LLM.int8(): 8-bit matrix
multiplication for transformers at scale", NeurIPS 2022, `arXiv:2208.07339
<https://arxiv.org/abs/2208.07339>`__.

.. minigallery:: ../../examples/efficiency/quantization/plot_13_llm_int8.py

2022 -- FlashAttention
----------------------

Dao and colleagues made attention IO-aware: tile :math:`Q`, :math:`K` and :math:`V` into
blocks that fit in on-chip SRAM, apply the online softmax across key blocks, and never write
the :math:`N \times N` score matrix to slow memory. The traffic drops from
:math:`\Theta(Nd + N^2)` to

.. math::

   \Theta\!\Big(\frac{N^2 d^2}{M}\Big) \quad\text{for SRAM size}\ d \le M \le N d .

*Implementation:* :func:`generativeaikit.efficiency.systems.flash.flash_attention` with
:func:`~generativeaikit.efficiency.systems.flash.block_sizes`, compared with
:func:`~generativeaikit.efficiency.systems.flash.naive_attention`; both count simulated reads and
writes of the slow memory. The example checks exact equality of the outputs and the traffic
scaling in :math:`N`.

*References:* T. Dao, D. Y. Fu, S. Ermon, A. Rudra and C. Ré, "FlashAttention: fast and
memory-efficient exact attention with IO-awareness", NeurIPS 2022, `arXiv:2205.14135
<https://arxiv.org/abs/2205.14135>`__.

.. minigallery:: ../../examples/efficiency/attention/plot_14_flash_attention.py

2022 -- GPTQ
------------

Frantar and colleagues made OBS fast enough for billion-parameter models by quantizing the
weights of a layer in a fixed column order, so the inverse Hessian is shared by all rows, and
by updating the not-yet-quantized weights in lazy blocks:

.. math::

   \delta_F = -\frac{w_q - \operatorname{quant}(w_q)}{[H_F^{-1}]_{qq}}\,
   (H_F^{-1})_{:,q}, \qquad H = 2 X^\top X .

*Implementation:* :func:`generativeaikit.efficiency.systems.gptq.gptq_quantize` against
:func:`~generativeaikit.efficiency.systems.gptq.rtn_quantize`, scored by
:func:`~generativeaikit.efficiency.systems.gptq.layer_error`. The example quantizes the TinyGPT
checkpoint at 2 to 5 bits and checks that with a diagonal Hessian GPTQ reduces to RTN. The
inverse Hessian is formed explicitly before its Cholesky factor, which is fine at this size.

*References:* E. Frantar, S. Ashkboos, T. Hoefler and D. Alistarh, "GPTQ: accurate
post-training quantization for generative pre-trained transformers", ICLR 2023,
`arXiv:2210.17323 <https://arxiv.org/abs/2210.17323>`__.

.. minigallery:: ../../examples/efficiency/quantization/plot_15_gptq.py

2023 -- SparseGPT
-----------------

Frantar and Alistarh applied the same column-by-column OBS update to pruning: in each block
of columns choose the mask by the OBS saliency, then compensate the remaining weights:

.. math::

   \varepsilon_{ij} = \frac{w_{ij}^2}{[H^{-1}]_{jj}^2}, \qquad
   W_{:,j+1:} \leftarrow W_{:,j+1:} - \frac{W_{:,j}}{[H^{-1}]_{jj}}\, H^{-1}_{j,j+1:} .

*Implementation:* :func:`generativeaikit.efficiency.systems.pruning.sparsegpt_prune`. The example
compares it with magnitude pruning on the TinyGPT checkpoint, unstructured and in the
2:4 pattern, and checks that every group of four weights keeps exactly two. Like the paper,
:func:`~generativeaikit.efficiency.systems.model.compress_model` compresses the layers sequentially,
each on the inputs of the already pruned layers before it.

*References:* E. Frantar and D. Alistarh, "SparseGPT: massive language models can be
accurately pruned in one-shot", ICML 2023, `arXiv:2301.00774
<https://arxiv.org/abs/2301.00774>`__.

.. minigallery:: ../../examples/efficiency/pruning/plot_16_sparsegpt.py

2023 -- Heavy-Hitter Oracle
---------------------------

Zhang and colleagues observed that a few tokens receive most of the attention mass. H2O keeps
a fixed KV-cache budget split between the most recent tokens and the "heavy hitters" with the
largest accumulated attention, and evicts the rest:

.. math::

   \mathcal S_t = \operatorname{Recent}_r(t) \cup
   \operatorname{top}_{B - r}\Big\{ j : \sum_{s \le t} a_{s j} \Big\} .

*Implementation:* :func:`generativeaikit.efficiency.systems.serving.evict_attention` with the
``"h2o"``, ``"recent"`` and ``"random"`` policies. On simulated heads with heavy hitters
H2O wins clearly; the TinyGPT heads attend locally and the premise fails, so the recent window
beats it. The check recomputes every bounded step from the reported cache contents.

*References:* Z. Zhang et al., "H2O: Heavy-Hitter Oracle for efficient generative inference
of large language models", NeurIPS 2023, `arXiv:2306.14048
<https://arxiv.org/abs/2306.14048>`__.

.. minigallery:: ../../examples/efficiency/serving/plot_17_h2o.py

2023 -- PagedAttention
----------------------

Kwon and colleagues stored the KV cache in fixed-size blocks mapped through a per-request
block table, like virtual memory pages. Contiguous allocation reserves the maximum length for
every request; paging wastes at most one partly filled block:

.. math::

   \text{waste}_{\text{paged}} < B \ \text{slots per request}, \qquad
   \text{waste}_{\text{contig}} = L_{\max} - L .

*Implementation:* :class:`generativeaikit.efficiency.systems.serving.BlockAllocator`,
:func:`~generativeaikit.efficiency.systems.serving.paged_attention` and
:func:`~generativeaikit.efficiency.systems.serving.simulate_serving` on a synthetic
:func:`~generativeaikit.efficiency.systems.serving.request_trace`. The example checks that attention
through a block table equals contiguous attention and compares batch size and throughput of
the two allocators.

*References:* W. Kwon et al., "Efficient memory management for large language model serving
with PagedAttention", SOSP 2023, `arXiv:2309.06180 <https://arxiv.org/abs/2309.06180>`__.

.. minigallery:: ../../examples/efficiency/serving/plot_18_paged_attention.py

2023 -- QLoRA
-------------

Dettmers and colleagues fine-tuned LoRA adapters on top of a 4-bit base. Their NormalFloat4
data type places its 16 levels at quantiles of a standard normal, so blockwise absmax-scaled
Gaussian weights use every level equally:

.. math::

   q_i = \tfrac12\Big(\Phi^{-1}\big(\tfrac{i}{17}\big) + \Phi^{-1}\big(\tfrac{i+1}{17}\big)\Big),
   \qquad \hat w = s_b\, q_{c(w)},\ s_b = \max_{w \in b} |w| .

*Implementation:* :func:`generativeaikit.efficiency.systems.quantization.nf4_levels`,
:func:`~generativeaikit.efficiency.systems.quantization.nf4_quantize` and
:func:`~generativeaikit.efficiency.systems.lora.apply_lora` with ``quantize="nf4"``. The level
construction is simplified to symmetric halves with an exact zero; double quantization of the
scales and paged optimizers are omitted.

*References:* T. Dettmers, A. Pagnoni, A. Holtzman and L. Zettlemoyer, "QLoRA: efficient
finetuning of quantized LLMs", NeurIPS 2023, `arXiv:2305.14314
<https://arxiv.org/abs/2305.14314>`__.

.. minigallery:: ../../examples/efficiency/adaptation/plot_19_qlora.py

2023 -- Activation-aware weight quantization
--------------------------------------------

Lin and colleagues noticed that the weights that matter are those multiplied by large
activations. Scaling those input channels up before quantization, and the activations down,
protects them without mixed precision:

.. math::

   Q(W \operatorname{diag}(s))\, \operatorname{diag}(s)^{-1} X, \qquad
   s = \bar{|x|}^{\alpha},\ \alpha^\star = \arg\min_\alpha
   \lVert Q(W \operatorname{diag}(s))\operatorname{diag}(s)^{-1} X - W X \rVert .

*Implementation:* :func:`generativeaikit.efficiency.systems.gptq.awq_quantize` searches
:math:`\alpha` on a grid per layer. The example compares RTN, AWQ and GPTQ at 2 to 5 bits on
the TinyGPT checkpoint and checks that the :math:`\alpha = 0` candidate reproduces RTN.

*References:* J. Lin et al., "AWQ: activation-aware weight quantization for on-device LLM
compression and acceleration", MLSys 2024, `arXiv:2306.00978
<https://arxiv.org/abs/2306.00978>`__.

.. minigallery:: ../../examples/efficiency/quantization/plot_20_awq.py

2024 -- BitNet b1.58 [check]
----------------------------

Ma and colleagues trained transformers whose linear layers hold ternary weights
:math:`\{-1, 0, 1\}`, about 1.58 bits each, with 8-bit activations. The weights are scaled by
their mean absolute value and rounded; the straight-through estimator passes gradients to a
latent full-precision copy:

.. math::

   \widetilde W = \operatorname{clip}\!\Big(\operatorname{round}\Big(\frac{W}{\gamma +
   \epsilon}\Big), -1, 1\Big), \qquad \gamma = \frac{1}{nm} \sum_{ij} |W_{ij}| .

Matrix products then need only additions and subtractions.

*Implementation:* :class:`generativeaikit.efficiency.systems.bitnet.BitLinear`,
:func:`~generativeaikit.efficiency.systems.bitnet.ternary_quantize` and
:func:`~generativeaikit.efficiency.systems.bitnet.bitnet`, which swaps every linear layer of a
TinyGPT. The example compares post-training ternarization with ternary-aware training, then
trains ternary and float models from scratch, and checks the straight-through gradient; the claim that ternary matches float holds in the
paper only from about 3B parameters, so the tiny model shows a gap.

*References:* S. Ma et al., "The era of 1-bit LLMs: all large language models are in 1.58
bits" (2024), `arXiv:2402.17764 <https://arxiv.org/abs/2402.17764>`__.

.. minigallery:: ../../examples/efficiency/quantization/plot_21_bitnet.py
