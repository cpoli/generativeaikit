# Changelog

## [Unreleased]

### Added

- Documentation: "Get started" (installation, conventions, troubleshooting), "Find a
  function" (tables from a task to the function and an example), "Learn" and "About"
  (citation, how results are checked).
- A test runs the Python blocks of the README and the hand-written documentation pages
  and checks the values they print.
- `reasoning`: five more breakthroughs in the history, each with an example and an exercise:
  what demonstrations teach, irrelevant context, the reversal curse, pause and filler tokens,
  and monitoring the chain of thought. New functions and classes: `demonstration_world`,
  `DemonstrationWorld`, `train_demonstrations`, `demonstration_table`, `clause_problems`,
  `train_clauses`, `distractor_table`, `reversal_curse`, `ReversalReport`, `filler_problems`,
  `train_filler`, `filler_accuracy`, `train_monitored_policy`, `MonitorHistory` and
  `plot_monitor_history`, and four bundled `filler_*` models.
- `pretraining`: eight more breakthroughs in the history, each with an example and an exercise:
  greedy layer-wise pretraining, LARS and LAMB, RoBERTa, the denoisers BART, UniLM and UL2,
  quality filters for web text, GPT-3's few-shot learning, domain-adaptive pretraining, and
  TinyStories and phi-1. New functions and classes: `DeepSigmoidNet`, `greedy_pretrain`, `LARS`,
  `LAMB`, `prefix_lm`, `text_infilling`, `mixture_of_denoisers`, `web_documents`,
  `WebDocuments`, `quality_rules`, `NGramPerplexity`, `QualityClassifier`, `task_family`,
  `few_shot_documents`, `FewShotDocuments`, `few_shot_accuracy`, `few_shot_ceiling`,
  `template_stories`, `grade_story` and `StoryGrade`.
- `adversarial`: eight more breakthroughs in the history, each with an example and an exercise:
  domain-adversarial training, the least-squares GAN, InfoGAN, BiGAN, optimistic and
  extragradient training, the hinge loss with the projection discriminator and self-attention,
  StyleGAN2, and augmentation for small datasets. `train_gan` gains the `"least_squares"` loss
  and an `augment` option, and `quadratic_game` and `dirac_gan` the methods `"extragradient"`
  and `"optimistic"`. New functions and classes: `train_domain_adversarial`,
  `DomainAdversarialNet`, `DomainAdaptation`, `grad_reverse`, `reversal_schedule`,
  `train_infogan`, `InfoGANResult`, `information_bound`, `code_information`, `train_bigan`,
  `BiGANResult`, `ProjectionDiscriminator`, `SelfAttention2d`, `modulated_conv2d`,
  `StyleGenerator2`, `path_lengths`, `path_length_penalty`, `diff_augment`, `AdaptiveAugment`
  and `rotation_mixing`.
- `adversarial`: two further breakthroughs, each with an example and an exercise: relativistic
  GANs with R3GAN, and generative adversarial imitation learning. `train_gan` gains the
  `"relativistic"` loss and the `r2` penalty on generated samples, and `generator_loss` an
  optional `real` argument. New functions and classes: `train_gail`, `ImitationResult`,
  `behavior_cloning`, `occupancy`, `demonstrations`, `optimal_policy` and `gridworld`.
- `tokens`: seven more breakthroughs in the history, each with its own examples and exercises:
  hierarchical softmax and noise-contrastive estimation, word2vec as matrix factorization,
  aligning word vectors across languages, paragraph vectors and sentence embeddings, weight
  tying, ELMo, and the cost of tokenization. New functions and classes: `huffman_tree`,
  `HuffmanTree`, `nce_loss`, `train_output_layer`, `OutputLayerFit`, `shifted_pmi`,
  `sgns_objective`, `factorize_sgns`, `sppmi_embeddings`, `procrustes`, `fit_translation`,
  `csls`, `translate`, `translation_precision`, `paragraph_vectors`, `mean_pool`,
  `train_siamese`, `BiLM`, `train_bilm`, `scalar_mix`, `train_language_model`, `TyingRun`,
  `tokenization_premium`, `group_digits` and `chunk_predictability`.
- `pretraining`: five more breakthroughs in the history, each with an example and an exercise:
  weight averaging and model soups, elastic weight consolidation, data, tensor and pipeline
  parallelism, XLNet, and model collapse. New functions and classes: `WeightAverage`,
  `average_states`, `greedy_soup`, `fisher_diagonal`, `ewc_penalty`, `data_parallel_gradients`,
  `tensor_parallel_mlp`, `TensorParallelResult`, `pipeline_schedule`, `pipeline_utilization`,
  `zero_memory`, `permutation_masks`, `PermutationLM`, `permutation_loss`, `gaussian_collapse`,
  `ngram_collapse`, `CollapseRun` and `DataPolicy`.
- `attention`: ten more breakthroughs in the history, each with an example and an exercise:
  pointer networks, self-attention before the transformer, the encoder-decoder transformer,
  Transformer-XL, RMSNorm, Reformer, Linformer and Performer, query-key normalization, rank
  collapse, YaRN and the differential transformer. New functions and classes:
  `PointerNetwork`, `DecomposableAttention`, `StructuredSelfAttention`,
  `redundancy_penalty`, `CrossAttention`, `EncoderDecoder`, `XLAttention`, `TransformerXL`,
  `lsh_buckets`, `lsh_mask`, `linformer_attention`, `orthogonal_gaussians`,
  `positive_features`, `performer_attention`, `QKNormAttention`, `DifferentialAttention`,
  `rank_collapse`, `rank_one_distance`, `yarn_frequencies`, `yarn_temperature` and
  `YaRNAttention`.
- `alignment`: eight more breakthroughs in the history, each with an example and an exercise:
  TRPO and generalized advantages, learning to summarize, helpful-harmless training and red
  teaming, RAFT, jailbreaks and the refusal direction, weak-to-strong generalization, sleeper
  agents, and ORPO and SimPO (also methods of `optimize_preferences`). New functions and
  classes: `gae`, `conjugate_gradient`, `policy_kl`, `softmax_fisher`, `trust_region_step`,
  `select_best`, `optimize_ranked`, `win_rate`, `red_team`, `RedTeam`, `operand_prompts`,
  `refusal_tasks`, `RefusalTasks`, `train_assistant`, `residual_forward`,
  `refusal_direction`, `ablate_direction`, `gcg_attack`, `performance_gap_recovered`,
  `confidence_loss`, `sleeper_data`, `triggered`, `alignment_faking`, `orpo_loss` and
  `simpo_loss`.
- `neural`: seven more breakthroughs in the history, each with an example and an exercise:
  stochastic gradient descent, momentum, AdaGrad and RMSProp, gradient clipping, He
  initialization (until now part of the ResNet entry), random labels and the neural tangent
  kernel. `neural.systems.history` gains `Nesterov`, `AdaGrad`, `RMSProp`, `NTKNet`,
  `empirical_ntk` and `relu_ntk`.
- `recurrent`: seven more breakthroughs in the history, each with an example and an exercise:
  the theory of Hopfield capacity, real-time recurrent learning, bidirectional networks, the
  forget gate (until now part of the LSTM entry), echo state networks, identity and orthogonal
  recurrent weights, and dense associative memory. New functions and classes: `critical_load`,
  `ags_overlap`, `dense_recall`, `rtrl`, `train_rtrl`, `NoForgetCell`, `IdentityCell`,
  `CellNet`, `BidirectionalNet`, `unitary_matrix`, `Reservoir`, `echo_state_reservoir`,
  `reservoir_states`, `ridge_readout`, `memory_capacity`, `latch_stream`, `neighbour_sum`,
  `adding_problem` and `mackey_glass`.
- `efficiency`: thirteen more breakthroughs in the history, each with an example and an exercise:
  binarized networks, adapters, prefix tuning, continuous batching, SmoothQuant, the
  rotations of QuIP and QuaRot, sequence-level distillation, pruning of heads and filters,
  DistilBERT, RadixAttention, the separation of prefill from decode, Mixtral and DeepSeekMoE,
  and KIVI. New functions and classes: `binarize`, `BinaryLinear`,
  `BinaryMLP`, `xnor_matmul`, `AdapterLinear`, `apply_adapters`, `PrefixAttention`,
  `apply_prefix`, `smooth_scales`, `hadamard`, `random_rotation`, `incoherence`,
  `quantized_matmul`, `PrunedAttention`, `head_importance`, `prune_heads`, `prune_neurons`,
  `keep_layers`, `PrefixCache`, `prefix_hit_rate`, `simulate_phases`, `PhaseResult`,
  `minmax_quantize` and `QuantizedKVCache`. `simulate_serving` takes `batching="static"` (default
  `"continuous"`, as before), and `MoELayer` takes `shared` (default 0).
- `ngrams`: six more breakthroughs in the history, each with an example and an exercise:
  Laplace's rule and additive smoothing, the noisy channel, the cache language model, PPM and
  Witten-Bell smoothing, absolute discounting and maximum-entropy models. New functions and
  classes: `witten_bell`, `absolute_discounting`, `ppm_code_lengths`, `garble`,
  `spelling_candidates`, `noisy_channel_decode`, `cache_frequencies`, `cache_probabilities`,
  `train_maxent` and `MaxEntModel`.
- `diffusion`: seven more breakthroughs in the history, each with an example and an exercise:
  denoising from the score (Robbins and Tweedie), variational diffusion models, editing and
  inverse problems (SDEdit, RePaint, DPS), DPM-Solver, ControlNet, masked and score-entropy
  text diffusion (SEDD, MDLM) and distribution matching distillation. New functions:
  `robbins_estimate`, `tweedie`, `vdm_loss`, `vdm_bound`, `linear_gamma`,
  `low_variance_gamma`, `gamma_scales`, `sdedit`, `repaint_sample`, `dps_sample`,
  `linear_posterior`, `dpm_solver_sample`, `dpm_solver_pp_sample`, `half_log_snr`,
  `time_from_half_log_snr`, `ControlNet`, `exact_logits`, `absorbing_ratios`,
  `score_entropy`, `mdlm_sample`, `x_loss`, `dmd_gradient` and `dmd_loss`.
- `tools`: seven more breakthroughs in the history, each with an example and an exercise:
  relevance feedback (Rocchio and HyDE), PageRank, neural Turing machines, cross-encoder
  re-ranking, REALM, program-aided language models and prompt injection. New functions and
  classes: `rocchio`, `hyde`, `hypothetical_documents`, `vocabulary_gap_task`,
  `precision_at_k`, `pagerank`, `web_graph`, `NeuralTuringMachine`, `LSTMCopier`,
  `copy_sequences`, `train_copy`, `copy_accuracy`, `CrossEncoder`, `match_reports`,
  `train_cross_encoder`, `rerank`, `RealmModel`, `document_gain`, `train_realm`,
  `word_problems`, `write_program`, `run_program`, `train_arithmetic`, `mental_arithmetic`,
  `injection_tasks`, `run_assistant` and `injection_rates`.
- `multimodal`: seven more breakthroughs in the history, each with an example and an exercise:
  canonical correlation analysis, connectionist temporal classification, visual question
  answering, wav2vec 2.0, the Perceiver, the modality gap and object hallucination (POPE).
  New functions and classes: `cca`, `cca_from_covariance`, `caption_counts`, `cca_retrieval`,
  `tone_speech`, `collapse`, `ctc_loss`, `ctc_posterior`, `uniform_alignment`, `CTCNet`,
  `train_ctc`, `transcribe`, `label_error_rate`, `ask_open_questions`, `question_text`,
  `VQANet`, `train_open_vqa`, `open_vqa_accuracy`, `span_mask`, `Wav2Vec`,
  `pretrain_wav2vec`, `readout_error`, `image_elements`, `audio_elements`,
  `attention_pairs`, `Perceiver`, `train_perceiver`, `perceiver_accuracy`, `modality_gap`,
  `cone_cosine`, `shift_along_gap`, `matching_accuracy`, `object_scenes`, `co_occurrence`,
  `pope_questions`, `ObjectPoller`, `train_poller` and `poll_scores`.
- `interpretability`: seven more breakthroughs in the history, each with an example and an
  exercise: activation maximization, layer-wise relevance propagation with DeepLIFT, influence
  functions, Grad-CAM, sanity checks for saliency maps, control tasks for probes and causal
  abstraction. New functions and classes: `maximize_activation`, `roughness`,
  `FeatureVisualization`, `lrp`, `deeplift`, `fit_softmax`, `influence_on_loss`,
  `self_influence`, `leave_one_out`, `grad_cam`, `ShapeCNN`, `train_shape_cnn`, `shape_scenes`,
  `randomize_top_layers`, `rank_correlation`, `word_corpus`, `train_word_model`,
  `control_labels`, `probe_selectivity`, `Selectivity`, `equality_inputs`, `equality_label`,
  `train_equality`, `interchange`, `interchange_accuracy` and `align_subspace`.
- `evaluation`: seven more breakthroughs in the history, each with an example and an
  exercise: the Brier score, Shannon's guessing game, Cohen's kappa, precision, recall and
  the F-measure, bootstrap significance tests, annotation artifacts and length-controlled
  win rates. New functions and classes: `agreement_table`, `artifact_pmi`,
  `average_precision`, `bleu_from_statistics`, `bleu_statistics`, `brier_decomposition`,
  `brier_score`, `cohen_kappa`, `corrupt_sentences`, `expected_penalty`, `f_measure`,
  `fit_naive_bayes`, `guess_ranks`, `guessing_bounds`, `kappa_from_table`,
  `length_controlled_win_rate`, `length_feature`, `naive_bayes_scores`, `nli_dataset`,
  `pair_features`, `paired_bootstrap`, `precision_recall`, `precision_recall_curve`,
  `simulate_annotators`, `simulate_length_study`, `text_from_ranks`, `BootstrapComparison`,
  `BrierDecomposition`, `GuessingBounds`, `KappaResult`, `LengthControlFit`, `LengthStudy`,
  `NLIDataset`, `NaiveBayesClassifier` and `PrecisionRecallCurve`.
- `autoencoders`: seven more breakthroughs in the history, each with an example and an
  exercise: sparse coding, probabilistic PCA, deep autoencoders, conditional and
  semi-supervised VAEs, adversarial and Wasserstein autoencoders, Gumbel-softmax and the ladder
  VAE. New functions and classes: `dead_leaves_patches`, `whiten`, `sparse_codes`,
  `train_sparse_coding`, `fit_ppca`, `fit_ppca_em`, `ppca_posterior`, `ppca_log_likelihood`,
  `ppca_sample`, `pretrain_stack`, `unroll`, `train_conditional_vae`, `mmd`, `train_wae`,
  `sample_wae`, `gumbel_noise`, `gumbel_softmax`, `exact_categorical_gradient`,
  `categorical_gradients`, `precision_weighted`, `train_ladder_vae`, `ConditionalVAE`,
  `ConditionalVAETraining`, `LadderTraining`, `LadderVAE`, `PPCA`, `SparseCoding` and
  `WAETraining`.
- `decoding`: seven more breakthroughs in the history, each with an example and an exercise:
  forward-backward and posterior decoding, temperature, minimum Bayes risk decoding, the
  repetition penalty, controlled decoding with a classifier (GeDi, FUDGE), distortion-free
  watermarks (Gumbel, SynthID-Text), and EAGLE and lookahead decoding. New functions and
  classes: `forward_backward`, `entropy`, `temperature_for_entropy`, `mbr_decode`,
  `ngram_f1`, `repetition_penalty`, `repetition_penalty_processor`, `attribute_logits`,
  `control_processor`, `gedi_discriminator`, `fudge_discriminator`,
  `gumbel_watermark_processor`, `detect_gumbel_watermark`, `tournament_probs`,
  `tournament_processor`, `detect_tournament_watermark`, `lookahead_decode`, `EagleHead`,
  `train_eagle`, `eagle_decode`, `HMMPosterior`, `MBRResult` and `WatermarkPValue`.
- `reasoning`: five more breakthroughs in the history, each with an example and an exercise:
  AlphaGo Zero and AlphaZero, in-context learning as implicit Bayesian inference, Self-Refine
  and the limits of self-correction, Faith and Fate, and Math-Shepherd. New functions and
  classes: `puct_search`, `train_self_play`, `concept_mixture`, `concept_posterior`,
  `implicit_bayes`, `self_refine`, `checker_feedback`, `self_feedback`, `multiplications`,
  `multiplication_split`, `train_multiplication`, `digit_accuracy`,
  `relative_information_gain`, `rollout_targets`, `ConceptMixture`, `Critic`,
  `ImplicitBayes`, `RefineHistory` and `SelfPlayHistory`. `complete` accepts `max_new=None`
  to fill the context.
- `scaling`: nine more breakthroughs in the history, each with an example and an exercise:
  the gradient noise scale, error predicted across scales, deep double descent, the
  explanation of scaling laws, routed models, data pruning, broken scaling laws, the
  quantization model and precision. New functions: `gradient_noise_scale`,
  `sgd_steps_to_target`, `fit_critical_batch`, `fit_constructive`, `epoch_wise_curve`,
  `spectral_regression_loss`, `routed_regression_loss`, `fit_routed`,
  `pruned_perceptron_error`, `fit_broken_power_law`, `quanta_loss`, `learn_quanta`,
  `quantize_model`, `quantization_degradation` and `fit_precision`, with a `precision`
  checkpoint.
- `flows`: seven more breakthroughs in the history, each with an example and an exercise:
  neural autoregressive flows, likelihood against typicality, dequantization and Flow++,
  augmented neural ODEs, Residual Flows (`ResidualFlow` gains `roulette`), flows on tori and
  spheres, and equivariant flows. New functions and classes: `NAF`, `sigmoidal_flow`,
  `sigmoidal_flow_inverse`, `VariationalDequantizer`, `dequantized_log_prob`,
  `discrete_log_prob`, `fit_dequantized`, `gaussian_likelihood_gap`, `typicality_scores`,
  `AugmentedODE`, `fit_ode_map`, `russian_roulette_log_det`, `mobius`, `TorusFlow`,
  `fit_torus`, `uniform_sphere`, `sphere_geodesic`, `SphereField`, `fit_sphere_matching`,
  `integrate_sphere`, `sphere_log_prob`, `particle_energy`, `sample_particles`,
  `mean_free_basis`, `RadialField`, `EquivariantFlow` and `centred_log_prob`.

### Changed

- The documentation homepage leads with a first model, cards by what the reader wants, and
  the history. The start-here, quickstart, glossary and contributing pages, which no menu
  listed, are now in the navigation; no address changed.
- `neural`: the API reference describes every parameter, with its shape and default, and
  what each function returns. In the history, each example belongs to one breakthrough.
- `diffusion`: the API reference describes every parameter, with its shape and default, and
  what each function returns.
- `tools`: the API reference describes every parameter, with its shape and default, and
  what each function returns.
- `multimodal`: the API reference describes every parameter, with its shape and default, and
  what each function returns.
- `interpretability`: the API reference describes every parameter, with its shape and default,
  and what each function returns.
- `decoding`: the API reference describes every parameter, with its shape and default, and
  what each function returns.
- `reasoning`: the API reference describes every parameter, with its shape and default, and
  what each function returns.
- `evaluation`: the API reference describes every parameter, with its shape and default, and
  what each function returns.
- `attention`: the API reference describes every parameter, with its shape and default, and
  what each function returns.
- `autoencoders`: the API reference describes every parameter, with its shape, and what each
  function returns.
- `tokens`: the API reference describes every parameter, with its shape, and what each
  function returns.
- `alignment`: the API reference describes every parameter, with its shape, and what each
  function returns.
- `pretraining`: the API reference describes every parameter, with its shape, and what each
  function returns.
- `recurrent`: the API reference describes every parameter, with its shape, and what each
  function returns.
- `ngrams`: the API reference describes every parameter, with its shape and default, and
  what each function returns.
- `scaling`: the API reference describes every parameter, with its shape, and what each
  function returns.
- `flows`: the API reference describes every parameter, with its shape, and what each
  function returns, with log-determinants in nats.
- `efficiency`: the API reference describes every parameter, with its shape, and what each
  function returns.
- `adversarial`: the API reference describes every parameter, with its shape and default, and
  what each function returns.
- `neural`: large arrays reuse freed memory instead of asking the operating system for
  fresh pages. On an Apple M4 a `SMALL_100K` training step takes roughly a fifth less time
  and peak memory falls by about 40%; results are bit-identical. Up to 256 MiB of freed
  memory is kept for reuse.
- Building the documentation runs only the new gallery examples and those that ran code
  changed since; the other plots are reused.
- CI runs only the tests affected by a push or pull request (`docs/affected_tests.py`),
  on Linux. Every test, with coverage and on macOS too, runs nightly and before a
  release, which is not published if one fails.
- The type check in CI rechecks only what changed, except nightly and before a release.

### Fixed

- `efficiency`: `MoELayer` no longer counts the last batch's `aux_loss` and `gate_values` as
  parameters after a forward pass, which also made `load_state_dict` reject a state saved
  before the pass.
- Documentation: long names in the links to the previous and next pages wrap on a phone.
- `reasoning`: the history page says that PRM800K holds 800,000 step labels, not 800,000
  solutions, and points to the reasoning results told on the alignment, scaling and tools pages.
- The documentation homepage declares the site root, not `/index.html`, as
  its canonical URL, `og:url` and sitemap entry, so search engines can
  index the address that other sites link to.
- `decoding`: `cfg_logits` no longer returns `nan`, nor `contrastive_logits` `+inf`, for a
  token that the unconditional or the amateur model gives zero probability.
- `reasoning`: `flat_monte_carlo` returns the move with the highest win rate. It used to
  return the first move whatever the playouts said.

## [0.1.0] - 2026-12-27

The first full release: nineteen subpackages, 334 gallery examples, and an exercise and
history page for each subpackage. It needs only NumPy (matplotlib for the plots) and runs
offline.

### Subpackages

- `neural`: tape-based autodiff, layers, optimizers, a seeded training loop and the reference
  TinyGPT.
- `ngrams`: Markov chains, smoothing and back-off, perplexity, and the count-based models before
  neural ones.
- `tokens`: byte-pair encoding, WordPiece, unigram and byte-level tokenizers, and word
  embeddings.
- `attention`: additive and dot-product attention, multi-head attention, positional encodings
  and the transformer block.
- `recurrent`: Hopfield memories, backpropagation through time, LSTMs, GRUs, linear attention
  and state-space layers.
- `autoencoders`: Boltzmann machines, linear and deep autoencoders, VAEs and discrete latent
  codes.
- `adversarial`: GANs on toy distributions, mode collapse, Wasserstein critics and conditional
  generators.
- `flows`: coupling and autoregressive flows, exact likelihoods, continuous flows and flow
  matching.
- `diffusion`: score matching, DDPM, DDIM and SDE samplers, guidance, latent diffusion and
  diffusion language models.
- `multimodal`: contrastive image-text pairs, captioning, vision transformers and text-to-image
  generation on synthetic shapes.
- `pretraining`: next-token and masked objectives, learning-rate schedules, μP and data
  mixtures.
- `scaling`: power laws in parameters, data and compute, compute-optimal allocation and double
  descent.
- `alignment`: reward models from preferences, RLHF, DPO and reinforcement learning from
  verifiable rewards.
- `decoding`: greedy and beam search, temperature, top-k and nucleus sampling, speculative
  decoding and watermarks.
- `efficiency`: pruning, quantization to ternary weights, distillation, mixtures of experts,
  LoRA and FlashAttention.
- `reasoning`: scratchpads and chain of thought, self-consistency, tree search and verifiers, on
  synthetic arithmetic.
- `tools`: sparse and dense retrieval, nearest-neighbour search, retrieval-augmented generation
  and simulated agents.
- `interpretability`: attribution, probes, induction heads, activation patching, superposition
  and sparse autoencoders.
- `evaluation`: perplexity and calibration, text metrics, generative-model metrics and ratings
  from comparisons.

### Added

- Docs: "Start here", quickstart, glossary, three cross-subpackage tutorials, and
  "From NumPy to PyTorch and JAX", six static pages with the kit's code beside the
  frameworks' (neither framework becomes a dependency).
- `notebooks/quickstart.ipynb`, which runs in Colab.
- `neural`: `BatchNorm`, `ConvTranspose2d`, `avg_pool`, `leaky_relu`, `softplus`, `abs` and
  `as_rng`; `TransformerBlock` takes `dropout=` and `causal=`; `TinyGPT.generate` accepts a
  `(B, T)` batch of prompts.
- README: a bullet and an image for each subpackage.
- earthsciencekit in the docs home's related toolkits.

### Changed

- The gradients of softplus and leaky ReLU at exactly 0 are now 0.5 and the negative
  slope (they were 0), as in PyTorch.

### Removed

- The "Scope and model boundaries" docs page and its links from the docs home and README.
- The outdated "package is being built" notes on the docs home and in the README.

## [0.1.0a1] - 2026-12-06

An early alpha that claims the `generativeaikit` name on PyPI. All nineteen
subpackages, their gallery examples, exercises and history pages are in, but the
integration pass and the full 0.1.0 release notes are still to come. Install it
with `pip install --pre generativeaikit`.

### Changed

- Renamed the project from `llmkit` to `generativeaikit`, since the old name was too close
  to an existing project. The import, the PyPI name, the repository and the
  `GENERATIVEAIKIT_GALLERY` variables all changed; nothing was released under the old name.

### Added

- Package scaffold: nineteen empty subpackages in six categories (`neural`,
  `ngrams`, `tokens`, `attention`, `recurrent`, `autoencoders`, `adversarial`,
  `flows`, `diffusion`, `multimodal`, `pretraining`, `scaling`, `alignment`,
  `decoding`, `efficiency`, `reasoning`, `tools`, `interpretability`,
  `evaluation`), shared argument validation (including NumPy arrays),
  constants, checkpoint loading and saving with size limits,
  `datasets.shakespeare` on a bundled ~1 MB public-domain corpus,
  documentation skeleton with the scope page, and CI, docs and release
  workflows.
