Training
========

Pretraining objectives, scaling laws, and learning from human preferences.

generativeaikit.pretraining
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Set up a pretraining objective
     - :func:`~generativeaikit.pretraining.causal_lm`, :func:`~generativeaikit.pretraining.mask_tokens`, :func:`~generativeaikit.pretraining.span_corruption`, :func:`~generativeaikit.pretraining.fill_in_the_middle`
     - :doc:`/api/gallery/pretraining/objectives/plot_08_span_corruption`
   * - Train a denoiser that also generates
     - :func:`~generativeaikit.pretraining.prefix_lm`, :func:`~generativeaikit.pretraining.text_infilling`, :func:`~generativeaikit.pretraining.mixture_of_denoisers`
     - :doc:`/api/gallery/pretraining/objectives/plot_21_denoisers`
   * - Pretrain a deep network one layer at a time
     - :func:`~generativeaikit.pretraining.greedy_pretrain`, :class:`~generativeaikit.pretraining.DeepSigmoidNet`
     - :doc:`/api/gallery/pretraining/transfer/plot_18_greedy_layerwise`
   * - Fine-tune a pretrained model
     - :class:`~generativeaikit.pretraining.Classifier`, :func:`~generativeaikit.pretraining.slanted_triangular`
     - :doc:`/api/gallery/pretraining/transfer/plot_05_ulmfit`
   * - Measure few-shot accuracy
     - :func:`~generativeaikit.pretraining.few_shot_documents`, :func:`~generativeaikit.pretraining.few_shot_accuracy`, :func:`~generativeaikit.pretraining.few_shot_ceiling`
     - :doc:`/api/gallery/pretraining/transfer/plot_23_few_shot`
   * - Probe what was learned
     - :func:`~generativeaikit.pretraining.linear_probe`
     - :doc:`/api/gallery/pretraining/transfer/plot_01_pretrain_then_finetune`
   * - Remove duplicates and measure memorization
     - :func:`~generativeaikit.pretraining.dedup_exact`, :func:`~generativeaikit.pretraining.extraction`
     - :doc:`/api/gallery/pretraining/data/plot_10_memorization`
   * - Schedule the learning rate
     - :func:`~generativeaikit.pretraining.sgdr`, :func:`~generativeaikit.pretraining.wsd`, :func:`~generativeaikit.pretraining.goyal_warmup`
     - :doc:`/api/gallery/pretraining/schedules/plot_02_sgdr`
   * - Train with float16
     - :func:`~generativeaikit.pretraining.mixed_precision_train`, :class:`~generativeaikit.pretraining.LossScaler`
     - :doc:`/api/gallery/pretraining/precision/plot_03_mixed_precision`
   * - Train with very large batches
     - :class:`~generativeaikit.pretraining.LARS`, :class:`~generativeaikit.pretraining.LAMB`
     - :doc:`/api/gallery/pretraining/optim/plot_19_lars_lamb`
   * - Orthogonalize the updates (Muon)
     - :class:`~generativeaikit.pretraining.Muon`, :func:`~generativeaikit.pretraining.newton_schulz`
     - :doc:`/api/gallery/pretraining/optim/plot_16_muon`
   * - Transfer a learning rate across widths
     - :func:`~generativeaikit.pretraining.mup_sweep`
     - :doc:`/api/gallery/pretraining/optim/plot_11_mup`
   * - Filter web text by quality
     - :func:`~generativeaikit.pretraining.quality_rules`, :class:`~generativeaikit.pretraining.NGramPerplexity`, :class:`~generativeaikit.pretraining.QualityClassifier`
     - :doc:`/api/gallery/pretraining/data/plot_22_web_filtering`
   * - Write and grade synthetic stories
     - :func:`~generativeaikit.pretraining.template_stories`, :func:`~generativeaikit.pretraining.grade_story`
     - :doc:`/api/gallery/pretraining/data/plot_25_tinystories`
   * - Weight the training sources
     - :func:`~generativeaikit.pretraining.doremi`, :func:`~generativeaikit.pretraining.mixture_sampler`
     - :doc:`/api/gallery/pretraining/data/plot_13_doremi`
   * - Average weights, or mix fine-tuned copies
     - :class:`~generativeaikit.pretraining.WeightAverage`, :func:`~generativeaikit.pretraining.greedy_soup`
     - :doc:`/api/gallery/pretraining/optim/plot_30_weight_averaging`
   * - Keep old knowledge while training on new text
     - :func:`~generativeaikit.pretraining.fisher_diagonal`, :func:`~generativeaikit.pretraining.ewc_penalty`
     - :doc:`/api/gallery/pretraining/transfer/plot_29_elastic_weight_consolidation`
   * - Split a training run over devices and count its memory
     - :func:`~generativeaikit.pretraining.pipeline_schedule`, :func:`~generativeaikit.pretraining.tensor_parallel_mlp`, :func:`~generativeaikit.pretraining.zero_memory`
     - :doc:`/api/gallery/pretraining/parallelism/plot_26_parallelism`
   * - Predict tokens in a random order (XLNet)
     - :class:`~generativeaikit.pretraining.PermutationLM`, :func:`~generativeaikit.pretraining.permutation_loss`
     - :doc:`/api/gallery/pretraining/objectives/plot_27_xlnet`
   * - Train on generated text, generation after generation
     - :func:`~generativeaikit.pretraining.ngram_collapse`, :func:`~generativeaikit.pretraining.gaussian_collapse`
     - :doc:`/api/gallery/pretraining/data/plot_28_model_collapse`

Everything else: :doc:`API reference </api/pretraining>` · :doc:`examples </api/gallery/pretraining/index>` · :doc:`exercises </exercises/pretraining>`.

generativeaikit.scaling
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Fit a power law
     - :func:`~generativeaikit.scaling.fit_power_law`
     - :doc:`/api/gallery/scaling/laws/plot_03_hestness`
   * - Fit a scaling law in size and data
     - :func:`~generativeaikit.scaling.fit_kaplan`, :func:`~generativeaikit.scaling.fit_chinchilla`, :func:`~generativeaikit.scaling.fit_isoflop`
     - :doc:`/api/gallery/scaling/laws/plot_05_kaplan`
   * - Put an uncertainty on the fit
     - :func:`~generativeaikit.scaling.bootstrap_chinchilla`
     - :doc:`/api/gallery/scaling/compute/plot_09_chinchilla`
   * - Choose a model size with inference in mind
     - :func:`~generativeaikit.scaling.inference_optimal`
     - :doc:`/api/gallery/scaling/compute/plot_14_sardana_frankle`
   * - See double descent
     - :func:`~generativeaikit.scaling.random_features_curve`, :func:`~generativeaikit.scaling.least_squares_curve`
     - :doc:`/api/gallery/scaling/theory/plot_04_double_descent`
   * - Load a grokking run
     - :func:`~generativeaikit.scaling.checkpoint_grokking`
     - :doc:`/api/gallery/scaling/phenomena/plot_10_grokking`
   * - Predict the gain from more samples
     - :func:`~generativeaikit.scaling.pass_at_k`, :func:`~generativeaikit.scaling.majority_vote_accuracy`, :func:`~generativeaikit.scaling.best_of_n_accuracy`
     - :doc:`/api/gallery/scaling/phenomena/plot_16_snell`
   * - See the test error fall twice during training
     - :func:`~generativeaikit.scaling.epoch_wise_curve`
     - :doc:`/api/gallery/scaling/theory/plot_18_deep_double_descent`
   * - Predict large runs from small ones
     - :func:`~generativeaikit.scaling.fit_constructive`
     - :doc:`/api/gallery/scaling/laws/plot_19_constructive_prediction`
   * - Fit a curve that bends or turns
     - :func:`~generativeaikit.scaling.fit_broken_power_law`
     - :doc:`/api/gallery/scaling/laws/plot_25_broken_scaling_laws`
   * - Fit models with experts
     - :func:`~generativeaikit.scaling.fit_routed`, :func:`~generativeaikit.scaling.routed_regression_loss`
     - :doc:`/api/gallery/scaling/laws/plot_23_routed_models`
   * - Choose a batch size
     - :func:`~generativeaikit.scaling.gradient_noise_scale`, :func:`~generativeaikit.scaling.sgd_steps_to_target`, :func:`~generativeaikit.scaling.fit_critical_batch`
     - :doc:`/api/gallery/scaling/compute/plot_22_gradient_noise_scale`
   * - Measure the loss added by rounding weights
     - :func:`~generativeaikit.scaling.quantize_model`, :func:`~generativeaikit.scaling.quantization_degradation`, :func:`~generativeaikit.scaling.fit_precision`
     - :doc:`/api/gallery/scaling/laws/plot_24_scaling_laws_for_precision`
   * - See where the exponents come from
     - :func:`~generativeaikit.scaling.spectral_regression_loss`, :func:`~generativeaikit.scaling.quanta_loss`, :func:`~generativeaikit.scaling.learn_quanta`
     - :doc:`/api/gallery/scaling/theory/plot_17_explaining_scaling_laws`
   * - Train on the hardest examples only
     - :func:`~generativeaikit.scaling.pruned_perceptron_error`
     - :doc:`/api/gallery/scaling/theory/plot_20_data_pruning`
   * - Estimate the dimension of data
     - :func:`~generativeaikit.scaling.two_nn_dimension`
     - :doc:`/api/gallery/scaling/theory/plot_06_manifold`

Everything else: :doc:`API reference </api/scaling>` · :doc:`examples </api/gallery/scaling/index>` · :doc:`exercises </exercises/scaling>`.

generativeaikit.alignment
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Collect preferences
     - :func:`~generativeaikit.alignment.collect_preferences`, :func:`~generativeaikit.alignment.simulated_human`
     - :doc:`/api/gallery/alignment/preferences/plot_03_reward_model`
   * - Train a reward model
     - :class:`~generativeaikit.alignment.RewardModel`, :func:`~generativeaikit.alignment.train_reward_model`
     - :doc:`/api/gallery/alignment/preferences/plot_03_reward_model`
   * - Optimize a policy on a reward (PPO, GRPO)
     - :func:`~generativeaikit.alignment.optimize_policy`, :func:`~generativeaikit.alignment.grpo_advantages`
     - :doc:`/api/gallery/alignment/rlvr/plot_14_grpo`
   * - Optimize on preference pairs (DPO and variants)
     - :func:`~generativeaikit.alignment.optimize_preferences`, :func:`~generativeaikit.alignment.ipo_loss`
     - :doc:`/api/gallery/alignment/direct/plot_10_dpo`
   * - Measure reward overoptimization
     - :func:`~generativeaikit.alignment.fit_goodhart`, :func:`~generativeaikit.alignment.best_of_n`
     - :doc:`/api/gallery/alignment/rlhf/plot_09_overoptimization`
   * - Rank items from comparisons
     - :func:`~generativeaikit.alignment.fit_bradley_terry`
     - :doc:`/api/gallery/alignment/preferences/plot_01_bradley_terry`
   * - Critique and revise answers
     - :func:`~generativeaikit.alignment.critique`, :func:`~generativeaikit.alignment.revise`
     - :doc:`/api/gallery/alignment/behaviour/plot_08_constitutional`
   * - Reward answers that can be checked
     - :func:`~generativeaikit.alignment.verifiable_reward`
     - :doc:`/api/gallery/alignment/rlvr/plot_15_rlvr`
   * - Estimate advantages; take a KL-bounded step
     - :func:`~generativeaikit.alignment.gae`, :func:`~generativeaikit.alignment.trust_region_step`
     - :doc:`/api/gallery/alignment/rlhf/plot_19_trpo_gae`
   * - Fine-tune on the best of several samples
     - :func:`~generativeaikit.alignment.optimize_ranked`, :func:`~generativeaikit.alignment.select_best`
     - :doc:`/api/gallery/alignment/rlvr/plot_26_raft`
   * - Optimize preferences without a reference model
     - :func:`~generativeaikit.alignment.orpo_loss`, :func:`~generativeaikit.alignment.simpo_loss`
     - :doc:`/api/gallery/alignment/direct/plot_25_orpo_simpo`
   * - Compare a policy with reference answers
     - :func:`~generativeaikit.alignment.win_rate`
     - :doc:`/api/gallery/alignment/preferences/plot_18_learning_to_summarize`
   * - Search for a model's failures
     - :func:`~generativeaikit.alignment.red_team`, :class:`~generativeaikit.alignment.RedTeam`
     - :doc:`/api/gallery/alignment/behaviour/plot_21_red_teaming`
   * - Attack or remove a refusal
     - :func:`~generativeaikit.alignment.gcg_attack`, :func:`~generativeaikit.alignment.refusal_direction`, :func:`~generativeaikit.alignment.ablate_direction`
     - :doc:`/api/gallery/alignment/behaviour/plot_24_jailbreaks_refusal`
   * - Plant a backdoor and test safety training
     - :func:`~generativeaikit.alignment.sleeper_data`, :func:`~generativeaikit.alignment.triggered`
     - :doc:`/api/gallery/alignment/behaviour/plot_23_sleeper_agents`
   * - Train on labels from a weaker model
     - :func:`~generativeaikit.alignment.confidence_loss`, :func:`~generativeaikit.alignment.performance_gap_recovered`
     - :doc:`/api/gallery/alignment/behaviour/plot_22_weak_to_strong`
   * - Load the bundled policies
     - :func:`~generativeaikit.alignment.load_policy`, :func:`~generativeaikit.alignment.load_reward_model`
     - :doc:`/api/gallery/alignment/rlhf/plot_07_instructgpt`

Everything else: :doc:`API reference </api/alignment>` · :doc:`examples </api/gallery/alignment/index>` · :doc:`exercises </exercises/alignment>`.
