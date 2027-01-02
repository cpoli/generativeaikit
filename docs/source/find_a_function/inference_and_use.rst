Inference and use
=================

Decoding, compression and serving, reasoning, and tools and retrieval.

generativeaikit.decoding
------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Generate tokens from any language model
     - :func:`~generativeaikit.decoding.generate`
     - :doc:`/api/gallery/decoding/sampling/plot_02_top_k`
   * - Sample with a cut-off
     - :func:`~generativeaikit.decoding.sample_top_p`, :func:`~generativeaikit.decoding.top_k_filter`, :func:`~generativeaikit.decoding.min_p_filter`, :func:`~generativeaikit.decoding.typical_filter`
     - :doc:`/api/gallery/decoding/sampling/plot_03_nucleus`
   * - Set the temperature, or the entropy
     - :func:`~generativeaikit.decoding.temperature_for_entropy`, :func:`~generativeaikit.decoding.entropy`
     - :doc:`/api/gallery/decoding/sampling/plot_17_temperature`
   * - Search for the most likely sequence
     - :func:`~generativeaikit.decoding.beam_search`, :func:`~generativeaikit.decoding.diverse_beam_search`
     - :doc:`/api/gallery/decoding/search/plot_07_beam_search`
   * - Find the best hidden path
     - :func:`~generativeaikit.decoding.viterbi`
     - :doc:`/api/gallery/decoding/search/plot_06_viterbi`
   * - Get the probability of each hidden state
     - :func:`~generativeaikit.decoding.forward_backward`
     - :doc:`/api/gallery/decoding/search/plot_19_forward_backward`
   * - Pick the consensus of several samples
     - :func:`~generativeaikit.decoding.mbr_decode`, :func:`~generativeaikit.decoding.ngram_f1`
     - :doc:`/api/gallery/decoding/search/plot_18_minimum_bayes_risk`
   * - Decode faster with a draft model
     - :func:`~generativeaikit.decoding.speculative_decode`, :func:`~generativeaikit.decoding.train_medusa`
     - :doc:`/api/gallery/decoding/fast/plot_10_speculative`
   * - Decode faster without a draft model
     - :func:`~generativeaikit.decoding.lookahead_decode`, :func:`~generativeaikit.decoding.eagle_decode`
     - :doc:`/api/gallery/decoding/fast/plot_23_lookahead`
   * - Steer text towards an attribute
     - :func:`~generativeaikit.decoding.control_processor`, :func:`~generativeaikit.decoding.gedi_discriminator`, :func:`~generativeaikit.decoding.fudge_discriminator`
     - :doc:`/api/gallery/decoding/control/plot_21_classifier_control`
   * - Force the output to follow a grammar
     - :func:`~generativeaikit.decoding.compile_regex`, :func:`~generativeaikit.decoding.grammar_processor`
     - :doc:`/api/gallery/decoding/control/plot_16_grammar`
   * - Watermark text and detect it
     - :func:`~generativeaikit.decoding.watermark_processor`, :func:`~generativeaikit.decoding.detect_watermark`
     - :doc:`/api/gallery/decoding/control/plot_15_watermark`
   * - Watermark without changing the distribution
     - :func:`~generativeaikit.decoding.gumbel_watermark_processor`, :func:`~generativeaikit.decoding.tournament_processor`
     - :doc:`/api/gallery/decoding/control/plot_22_distortion_free_watermarks`
   * - Stop text from looping
     - :func:`~generativeaikit.decoding.repetition_penalty_processor`
     - :doc:`/api/gallery/decoding/sampling/plot_20_repetition_penalty`
   * - Measure repetition
     - :func:`~generativeaikit.decoding.repetition_rate`
     - :doc:`/api/gallery/decoding/sampling/plot_02_top_k`

Everything else: :doc:`API reference </api/decoding>` · :doc:`examples </api/gallery/decoding/index>` · :doc:`exercises </exercises/decoding>`.

generativeaikit.efficiency
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Quantize weights
     - :func:`~generativeaikit.efficiency.absmax_quantize`, :func:`~generativeaikit.efficiency.gptq_quantize`, :func:`~generativeaikit.efficiency.awq_quantize`, :func:`~generativeaikit.efficiency.nf4_quantize`
     - :doc:`/api/gallery/efficiency/quantization/plot_13_llm_int8`
   * - Quantize activations with outliers
     - :func:`~generativeaikit.efficiency.smooth_scales`, :func:`~generativeaikit.efficiency.random_rotation`, :func:`~generativeaikit.efficiency.quantized_matmul`
     - :doc:`/api/gallery/efficiency/quantization/plot_26_smoothquant`
   * - Train one-bit weights
     - :class:`~generativeaikit.efficiency.BinaryLinear`, :class:`~generativeaikit.efficiency.BinaryMLP`, :func:`~generativeaikit.efficiency.binarize`
     - :doc:`/api/gallery/efficiency/quantization/plot_22_binary_networks`
   * - Fine-tune a few parameters (LoRA)
     - :func:`~generativeaikit.efficiency.apply_lora`, :func:`~generativeaikit.efficiency.merge_lora`
     - :doc:`/api/gallery/efficiency/adaptation/plot_11_lora`
   * - Steer a frozen model with adapters or a prefix
     - :func:`~generativeaikit.efficiency.apply_adapters`, :func:`~generativeaikit.efficiency.apply_prefix`
     - :doc:`/api/gallery/efficiency/adaptation/plot_23_adapters`
   * - Prune weights
     - :func:`~generativeaikit.efficiency.magnitude_prune`, :func:`~generativeaikit.efficiency.sparsegpt_prune`, :func:`~generativeaikit.efficiency.obs_prune`
     - :doc:`/api/gallery/efficiency/pruning/plot_16_sparsegpt`
   * - Remove whole heads, neurons or layers
     - :func:`~generativeaikit.efficiency.head_importance`, :func:`~generativeaikit.efficiency.prune_heads`, :func:`~generativeaikit.efficiency.prune_neurons`, :func:`~generativeaikit.efficiency.keep_layers`
     - :doc:`/api/gallery/efficiency/pruning/plot_29_head_pruning`
   * - Find a lottery ticket
     - :func:`~generativeaikit.efficiency.find_ticket`
     - :doc:`/api/gallery/efficiency/pruning/plot_10_lottery_ticket`
   * - Distil a model
     - :func:`~generativeaikit.efficiency.distillation_loss`, :func:`~generativeaikit.efficiency.soft_targets`
     - :doc:`/api/gallery/efficiency/distillation/plot_05_knowledge_distillation`
   * - Route tokens to experts
     - :class:`~generativeaikit.efficiency.MoELayer`, :class:`~generativeaikit.efficiency.MixtureOfExperts`
     - :doc:`/api/gallery/efficiency/experts/plot_07_noisy_top_k`
   * - Compute attention in blocks
     - :func:`~generativeaikit.efficiency.flash_attention`
     - :doc:`/api/gallery/efficiency/attention/plot_14_flash_attention`
   * - Simulate a server under load, with static or continuous batching
     - :func:`~generativeaikit.efficiency.simulate_serving`, :func:`~generativeaikit.efficiency.request_trace`
     - :doc:`/api/gallery/efficiency/serving/plot_18_paged_attention`
   * - Shrink the KV cache
     - :func:`~generativeaikit.efficiency.evict_attention`
     - :doc:`/api/gallery/efficiency/serving/plot_17_h2o`
   * - Round the KV cache to a few bits
     - :class:`~generativeaikit.efficiency.QuantizedKVCache`, :func:`~generativeaikit.efficiency.minmax_quantize`
     - :doc:`/api/gallery/efficiency/serving/plot_34_kivi`
   * - Reuse the cache of shared prompt prefixes
     - :class:`~generativeaikit.efficiency.PrefixCache`, :func:`~generativeaikit.efficiency.prefix_hit_rate`
     - :doc:`/api/gallery/efficiency/serving/plot_31_radix_attention`
   * - Compare shared and separate prefill machines
     - :func:`~generativeaikit.efficiency.simulate_phases`
     - :doc:`/api/gallery/efficiency/serving/plot_32_prefill_decode`

Everything else: :doc:`API reference </api/efficiency>` · :doc:`examples </api/gallery/efficiency/index>` · :doc:`exercises </exercises/efficiency>`.

generativeaikit.reasoning
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Prompt with worked steps
     - :func:`~generativeaikit.reasoning.chain_prompting`
     - :doc:`/api/gallery/reasoning/prompting/plot_05_chain_of_thought`
   * - Vote over several answers
     - :func:`~generativeaikit.reasoning.self_consistency`
     - :doc:`/api/gallery/reasoning/verification/plot_07_self_consistency`
   * - Choose between samples
     - :func:`~generativeaikit.reasoning.best_of_n`, :func:`~generativeaikit.reasoning.sample_solutions`
     - :doc:`/api/gallery/reasoning/verification/plot_12_process_reward`
   * - Break a problem into smaller ones
     - :func:`~generativeaikit.reasoning.least_to_most`
     - :doc:`/api/gallery/reasoning/prompting/plot_08_least_to_most`
   * - Search over partial solutions
     - :func:`~generativeaikit.reasoning.tree_of_thoughts`, :func:`~generativeaikit.reasoning.uct_search`
     - :doc:`/api/gallery/reasoning/search/plot_11_tree_of_thoughts`
   * - Limit or extend the thinking
     - :func:`~generativeaikit.reasoning.budget_curve`, :func:`~generativeaikit.reasoning.budget_processor`
     - :doc:`/api/gallery/reasoning/prompting/plot_16_budget_forcing`
   * - Train on the model's own correct reasoning
     - :func:`~generativeaikit.reasoning.star`
     - :doc:`/api/gallery/reasoning/training/plot_09_star`
   * - Reason in latent space
     - :func:`~generativeaikit.reasoning.train_coconut`
     - :doc:`/api/gallery/reasoning/training/plot_15_coconut`
   * - Compare in-context learning with gradient descent
     - :func:`~generativeaikit.reasoning.gd_predictions`, :func:`~generativeaikit.reasoning.compare_icl`
     - :doc:`/api/gallery/reasoning/analysis/plot_10_icl_regression`
   * - Test whether the reasoning is faithful
     - :func:`~generativeaikit.reasoning.bias_report`
     - :doc:`/api/gallery/reasoning/analysis/plot_13_unfaithful_cot`
   * - Search with a learned policy and value
     - :func:`~generativeaikit.reasoning.train_self_play`, :func:`~generativeaikit.reasoning.puct_search`
     - :doc:`/api/gallery/reasoning/search/plot_17_alphazero`
   * - Infer a hidden concept from a prompt
     - :func:`~generativeaikit.reasoning.concept_posterior`, :func:`~generativeaikit.reasoning.implicit_bayes`
     - :doc:`/api/gallery/reasoning/analysis/plot_18_implicit_bayes`
   * - Let a model revise its answers
     - :func:`~generativeaikit.reasoning.self_refine`, :func:`~generativeaikit.reasoning.checker_feedback`, :func:`~generativeaikit.reasoning.self_feedback`
     - :doc:`/api/gallery/reasoning/verification/plot_19_self_refine`
   * - Find shortcuts to parts of an answer
     - :func:`~generativeaikit.reasoning.relative_information_gain`, :func:`~generativeaikit.reasoning.digit_accuracy`
     - :doc:`/api/gallery/reasoning/analysis/plot_20_faith_and_fate`
   * - Label reasoning steps without annotators
     - :func:`~generativeaikit.reasoning.rollout_targets`
     - :doc:`/api/gallery/reasoning/verification/plot_21_math_shepherd`
   * - Find out what the demonstrations in a prompt contribute
     - :func:`~generativeaikit.reasoning.demonstration_table`, :func:`~generativeaikit.reasoning.train_demonstrations`
     - :doc:`/api/gallery/reasoning/analysis/plot_22_demonstrations`
   * - Test a model on problems with irrelevant clauses
     - :func:`~generativeaikit.reasoning.clause_problems`, :func:`~generativeaikit.reasoning.distractor_table`
     - :doc:`/api/gallery/reasoning/analysis/plot_23_irrelevant_context`
   * - Test whether facts are recalled in both directions
     - :func:`~generativeaikit.reasoning.reversal_curse`
     - :doc:`/api/gallery/reasoning/analysis/plot_24_reversal_curse`
   * - Compare written steps with filler tokens
     - :func:`~generativeaikit.reasoning.train_filler`, :func:`~generativeaikit.reasoning.filler_accuracy`
     - :doc:`/api/gallery/reasoning/training/plot_25_filler_tokens`
   * - Train against a monitor of the chain of thought
     - :func:`~generativeaikit.reasoning.train_monitored_policy`
     - :doc:`/api/gallery/reasoning/verification/plot_26_cot_monitoring`

Everything else: :doc:`API reference </api/reasoning>` · :doc:`examples </api/gallery/reasoning/index>` · :doc:`exercises </exercises/reasoning>`.

generativeaikit.tools
---------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Search text by words
     - :func:`~generativeaikit.tools.build_index`, :func:`~generativeaikit.tools.sparse_search`
     - :doc:`/api/gallery/tools/search/plot_02_bm25`
   * - Search by learned vectors
     - :class:`~generativeaikit.tools.DualEncoder`, :func:`~generativeaikit.tools.train_retriever`, :func:`~generativeaikit.tools.dense_search`
     - :doc:`/api/gallery/tools/dense/plot_08_dpr`
   * - Improve a query with feedback or a written answer
     - :func:`~generativeaikit.tools.rocchio`, :func:`~generativeaikit.tools.hyde`
     - :doc:`/api/gallery/tools/search/plot_18_rocchio_hyde`
   * - Re-order search results
     - :func:`~generativeaikit.tools.train_cross_encoder`, :func:`~generativeaikit.tools.rerank`
     - :doc:`/api/gallery/tools/dense/plot_21_cross_encoder`
   * - Rank pages by their links
     - :func:`~generativeaikit.tools.pagerank`
     - :doc:`/api/gallery/tools/search/plot_19_pagerank`
   * - Search many vectors quickly
     - :class:`~generativeaikit.tools.HNSW`, :class:`~generativeaikit.tools.ProductQuantizer`, :class:`~generativeaikit.tools.HyperplaneLSH`
     - :doc:`/api/gallery/tools/search/plot_06_hnsw`
   * - Measure retrieval
     - :func:`~generativeaikit.tools.recall_at_k`, :func:`~generativeaikit.tools.success_at_k`
     - :doc:`/api/gallery/tools/search/plot_06_hnsw`
   * - Add retrieved text to a generator
     - :func:`~generativeaikit.tools.rag_inputs`, :func:`~generativeaikit.tools.rag_marginal`
     - :doc:`/api/gallery/tools/augmented/plot_09_rag`
   * - Improve a model with nearest neighbours
     - :func:`~generativeaikit.tools.build_datastore`, :func:`~generativeaikit.tools.knn_probs`
     - :doc:`/api/gallery/tools/augmented/plot_07_knn_lm`
   * - Train a retriever without labelled passages
     - :class:`~generativeaikit.tools.RealmModel`, :func:`~generativeaikit.tools.train_realm`
     - :doc:`/api/gallery/tools/augmented/plot_22_realm`
   * - Run an agent that thinks and acts
     - :func:`~generativeaikit.tools.react`, :func:`~generativeaikit.tools.reflexion`
     - :doc:`/api/gallery/tools/agents/plot_12_react`
   * - Teach a model to call a tool
     - :func:`~generativeaikit.tools.augment`, :func:`~generativeaikit.tools.generate_with_tool`
     - :doc:`/api/gallery/tools/agents/plot_13_toolformer`
   * - Solve a problem by running a program
     - :func:`~generativeaikit.tools.write_program`, :func:`~generativeaikit.tools.run_program`
     - :doc:`/api/gallery/tools/agents/plot_23_pal`
   * - Test an assistant against prompt injection
     - :func:`~generativeaikit.tools.injection_tasks`, :func:`~generativeaikit.tools.injection_rates`
     - :doc:`/api/gallery/tools/agents/plot_24_prompt_injection`
   * - Give a network a memory to write
     - :class:`~generativeaikit.tools.NeuralTuringMachine`
     - :doc:`/api/gallery/tools/memory/plot_20_ntm`
   * - Give agents a memory
     - :class:`~generativeaikit.tools.MemoryStream`, :func:`~generativeaikit.tools.village`
     - :doc:`/api/gallery/tools/memory/plot_17_generative_agents`

Everything else: :doc:`API reference </api/tools>` · :doc:`examples </api/gallery/tools/index>` · :doc:`exercises </exercises/tools>`.
