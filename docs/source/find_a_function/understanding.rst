Understanding
=============

What a model computes inside, and how to measure what it can do.

generativeaikit.interpretability
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Record or change activations
     - :func:`~generativeaikit.interpretability.run_with_cache`, :func:`~generativeaikit.interpretability.hooks`
     - :doc:`/api/gallery/interpretability/representations/plot_18_steering_vectors`
   * - Find induction heads
     - :func:`~generativeaikit.interpretability.induction_scores`
     - :doc:`/api/gallery/interpretability/circuits/plot_11_induction_heads`
   * - Read predictions layer by layer
     - :func:`~generativeaikit.interpretability.logit_lens`, :func:`~generativeaikit.interpretability.tuned_lens`
     - :doc:`/api/gallery/interpretability/representations/plot_09_logit_lens`
   * - Find which activation causes an answer
     - :func:`~generativeaikit.interpretability.patch_scan`, :func:`~generativeaikit.interpretability.patch_heads`, :func:`~generativeaikit.interpretability.causal_trace`
     - :doc:`/api/gallery/interpretability/circuits/plot_14_ioi_patching`
   * - Edit one fact
     - :func:`~generativeaikit.interpretability.rome_edit`
     - :doc:`/api/gallery/interpretability/circuits/plot_12_causal_tracing_rome`
   * - Steer a model
     - :func:`~generativeaikit.interpretability.steering_vector`, :func:`~generativeaikit.interpretability.add_vector_hook`
     - :doc:`/api/gallery/interpretability/representations/plot_18_steering_vectors`
   * - Train a probe
     - :func:`~generativeaikit.interpretability.train_probe`, :func:`~generativeaikit.interpretability.probe_accuracy`
     - :doc:`/api/gallery/interpretability/representations/plot_04_linear_probes`
   * - Learn sparse features
     - :func:`~generativeaikit.interpretability.train_dictionary`, :func:`~generativeaikit.interpretability.dictionary_stats`
     - :doc:`/api/gallery/interpretability/features/plot_17_saes`
   * - Attribute an output to its inputs
     - :func:`~generativeaikit.interpretability.integrated_gradients`, :func:`~generativeaikit.interpretability.saliency`, :func:`~generativeaikit.interpretability.kernel_shap`, :func:`~generativeaikit.interpretability.lime`
     - :doc:`/api/gallery/interpretability/attribution/plot_05_integrated_gradients`
   * - Trace a circuit of features
     - :func:`~generativeaikit.interpretability.attribution_graph`
     - :doc:`/api/gallery/interpretability/features/plot_19_attribution_graphs`
   * - Split a score over the inputs, layer by layer
     - :func:`~generativeaikit.interpretability.lrp`, :func:`~generativeaikit.interpretability.deeplift`
     - :doc:`/api/gallery/interpretability/attribution/plot_21_relevance_propagation`
   * - See where a convolutional network looks
     - :func:`~generativeaikit.interpretability.grad_cam`
     - :doc:`/api/gallery/interpretability/attribution/plot_23_grad_cam`
   * - Find the training examples behind a prediction, or wrong labels
     - :func:`~generativeaikit.interpretability.influence_on_loss`, :func:`~generativeaikit.interpretability.self_influence`
     - :doc:`/api/gallery/interpretability/attribution/plot_22_influence_functions`
   * - Test whether a saliency map depends on the model
     - :func:`~generativeaikit.interpretability.randomize_top_layers`, :func:`~generativeaikit.interpretability.rank_correlation`
     - :doc:`/api/gallery/interpretability/attribution/plot_24_saliency_sanity_checks`
   * - Find the input a unit likes best
     - :func:`~generativeaikit.interpretability.maximize_activation`
     - :doc:`/api/gallery/interpretability/features/plot_20_activation_maximization`
   * - Check that a probe did not just memorize
     - :func:`~generativeaikit.interpretability.probe_selectivity`
     - :doc:`/api/gallery/interpretability/representations/plot_25_control_tasks`
   * - Test whether a network follows a given algorithm
     - :func:`~generativeaikit.interpretability.interchange_accuracy`, :func:`~generativeaikit.interpretability.align_subspace`
     - :doc:`/api/gallery/interpretability/circuits/plot_26_causal_abstraction`

Everything else: :doc:`API reference </api/interpretability>` · :doc:`examples </api/gallery/interpretability/index>` · :doc:`exercises </exercises/interpretability>`.

generativeaikit.evaluation
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Compare text with references
     - :func:`~generativeaikit.evaluation.bleu`, :func:`~generativeaikit.evaluation.rouge_l`, :func:`~generativeaikit.evaluation.bertscore`
     - :doc:`/api/gallery/evaluation/text_metrics/plot_04_bleu`
   * - Score speech recognition
     - :func:`~generativeaikit.evaluation.word_error_rate`
     - :doc:`/api/gallery/evaluation/text_metrics/plot_01_levenshtein_wer`
   * - Measure perplexity
     - :func:`~generativeaikit.evaluation.perplexity`, :func:`~generativeaikit.evaluation.bits_per_character`
     - :doc:`/api/gallery/evaluation/likelihood/plot_02_perplexity`
   * - Check calibration and correct it
     - :func:`~generativeaikit.evaluation.reliability_diagram`, :func:`~generativeaikit.evaluation.fit_temperature`
     - :doc:`/api/gallery/evaluation/likelihood/plot_07_calibration`
   * - Rank models from votes
     - :func:`~generativeaikit.evaluation.bradley_terry`, :func:`~generativeaikit.evaluation.elo_ratings`
     - :doc:`/api/gallery/evaluation/comparisons/plot_16_chatbot_arena`
   * - Score multiple-choice questions
     - :func:`~generativeaikit.evaluation.evaluate_multiple_choice`
     - :doc:`/api/gallery/evaluation/likelihood/plot_11_multiple_choice`
   * - Score generated code
     - :func:`~generativeaikit.evaluation.pass_at_k`
     - :doc:`/api/gallery/evaluation/comparisons/plot_12_pass_at_k`
   * - Compare generated samples with real ones
     - :func:`~generativeaikit.evaluation.fid`, :func:`~generativeaikit.evaluation.mauve`, :func:`~generativeaikit.evaluation.prd_curve`
     - :doc:`/api/gallery/evaluation/generative/plot_08_fid`
   * - Detect data seen in training
     - :func:`~generativeaikit.evaluation.membership_scores`, :func:`~generativeaikit.evaluation.auroc`
     - :doc:`/api/gallery/evaluation/likelihood/plot_15_min_k_prob`
   * - Correct a biased judge
     - :func:`~generativeaikit.evaluation.fit_position_bias`, :func:`~generativeaikit.evaluation.judge_pairs`
     - :doc:`/api/gallery/evaluation/comparisons/plot_14_llm_judge`
   * - Shorten a benchmark
     - :func:`~generativeaikit.evaluation.fit_irt`, :func:`~generativeaikit.evaluation.tiny_benchmark_estimate`
     - :doc:`/api/gallery/evaluation/comparisons/plot_17_tiny_benchmarks`
   * - Grade probability forecasts
     - :func:`~generativeaikit.evaluation.brier_score`, :func:`~generativeaikit.evaluation.brier_decomposition`
     - :doc:`/api/gallery/evaluation/likelihood/plot_18_brier_score`
   * - Estimate entropy from guesses
     - :func:`~generativeaikit.evaluation.guess_ranks`, :func:`~generativeaikit.evaluation.guessing_bounds`
     - :doc:`/api/gallery/evaluation/likelihood/plot_19_guessing_game`
   * - Check that annotators agree
     - :func:`~generativeaikit.evaluation.cohen_kappa`, :func:`~generativeaikit.evaluation.agreement_table`
     - :doc:`/api/gallery/evaluation/comparisons/plot_20_cohen_kappa`
   * - Score a detector of rare cases
     - :func:`~generativeaikit.evaluation.precision_recall`, :func:`~generativeaikit.evaluation.f_measure`, :func:`~generativeaikit.evaluation.average_precision`
     - :doc:`/api/gallery/evaluation/text_metrics/plot_21_f_measure`
   * - Test whether a difference is luck
     - :func:`~generativeaikit.evaluation.paired_bootstrap`, :func:`~generativeaikit.evaluation.bleu_statistics`
     - :doc:`/api/gallery/evaluation/text_metrics/plot_22_bootstrap_bleu`
   * - Find shortcuts in a benchmark
     - :func:`~generativeaikit.evaluation.artifact_pmi`, :func:`~generativeaikit.evaluation.fit_naive_bayes`
     - :doc:`/api/gallery/evaluation/comparisons/plot_23_annotation_artifacts`
   * - Remove a judge's length bias
     - :func:`~generativeaikit.evaluation.length_controlled_win_rate`
     - :doc:`/api/gallery/evaluation/comparisons/plot_24_length_control`

Everything else: :doc:`API reference </api/evaluation>` · :doc:`examples </api/gallery/evaluation/index>` · :doc:`exercises </exercises/evaluation>`.
