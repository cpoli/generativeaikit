Architectures
=============

Attention and its variants, position encodings, and recurrent and state-space models.

generativeaikit.attention
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Compute attention probabilities
     - :func:`~generativeaikit.attention.attention_probs`
     - :doc:`/api/gallery/attention/foundations/plot_03_scaled_dot_product`
   * - Run self-attention
     - :class:`~generativeaikit.attention.SelfAttention`
     - :doc:`/api/gallery/attention/foundations/plot_04_multi_head`
   * - Share keys and values between heads
     - :class:`~generativeaikit.attention.MultiQueryAttention`, :class:`~generativeaikit.attention.GroupedQueryAttention`, :class:`~generativeaikit.attention.MultiHeadLatentAttention`
     - :doc:`/api/gallery/attention/efficiency/plot_12_grouped_query`
   * - Encode positions
     - :class:`~generativeaikit.attention.RotaryAttention`, :class:`~generativeaikit.attention.ALiBiAttention`
     - :doc:`/api/gallery/attention/positions/plot_07_rotary_embeddings`
   * - Restrict attention to a window or a pattern
     - :func:`~generativeaikit.attention.sliding_window_mask`, :func:`~generativeaikit.attention.strided_mask`
     - :doc:`/api/gallery/attention/efficiency/plot_14_longformer`
   * - Read a stream with a fixed cache
     - :func:`~generativeaikit.attention.streaming_mask`, :func:`~generativeaikit.attention.sink_mass`
     - :doc:`/api/gallery/attention/streaming/plot_17_attention_sinks`
   * - Count the bytes of a KV cache
     - :func:`~generativeaikit.attention.cache_bytes`
     - :doc:`/api/gallery/attention/efficiency/plot_11_multi_query`
   * - Translate with attention over a recurrent encoder
     - :class:`~generativeaikit.attention.Seq2SeqAttention`
     - :doc:`/api/gallery/attention/foundations/plot_02_multiplicative_attention`
   * - Train a full Transformer
     - :class:`~generativeaikit.attention.TransformerLM`
     - :doc:`/api/gallery/attention/blocks/plot_15_pre_layer_norm`
   * - Translate with a full encoder-decoder transformer
     - :class:`~generativeaikit.attention.EncoderDecoder`, :class:`~generativeaikit.attention.CrossAttention`
     - :doc:`/api/gallery/attention/foundations/plot_20_encoder_decoder_transformer`
   * - Point at input positions
     - :class:`~generativeaikit.attention.PointerNetwork`
     - :doc:`/api/gallery/attention/foundations/plot_18_pointer_networks`
   * - Pool a sentence or compare two without recurrence
     - :class:`~generativeaikit.attention.StructuredSelfAttention`, :class:`~generativeaikit.attention.DecomposableAttention`
     - :doc:`/api/gallery/attention/foundations/plot_19_self_attention_before_transformers`
   * - Carry a memory across segments
     - :class:`~generativeaikit.attention.TransformerXL`
     - :doc:`/api/gallery/attention/positions/plot_21_transformer_xl`
   * - Extend the context of a rotary model
     - :class:`~generativeaikit.attention.YaRNAttention`, :func:`~generativeaikit.attention.yarn_frequencies`
     - :doc:`/api/gallery/attention/positions/plot_22_yarn`
   * - Approximate attention below quadratic cost
     - :func:`~generativeaikit.attention.lsh_mask`, :func:`~generativeaikit.attention.linformer_attention`, :func:`~generativeaikit.attention.performer_attention`
     - :doc:`/api/gallery/attention/efficiency/plot_23_subquadratic_attention`
   * - Bound the attention logits
     - :class:`~generativeaikit.attention.QKNormAttention`
     - :doc:`/api/gallery/attention/blocks/plot_26_qk_norm`
   * - Cancel noise common to two attention maps
     - :class:`~generativeaikit.attention.DifferentialAttention`
     - :doc:`/api/gallery/attention/blocks/plot_27_differential_transformer`
   * - Measure rank collapse with depth
     - :func:`~generativeaikit.attention.rank_collapse`, :func:`~generativeaikit.attention.rank_one_distance`
     - :doc:`/api/gallery/attention/blocks/plot_25_rank_collapse`

Everything else: :doc:`API reference </api/attention>` · :doc:`examples </api/gallery/attention/index>` · :doc:`exercises </exercises/attention>`.

generativeaikit.recurrent
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Train a recurrent network through time
     - :class:`~generativeaikit.recurrent.RecurrentNet`, :func:`~generativeaikit.recurrent.train_bptt`
     - :doc:`/api/gallery/recurrent/simple_rnns/plot_03_bptt`
   * - Learn online, one token at a time
     - :func:`~generativeaikit.recurrent.rtrl`, :func:`~generativeaikit.recurrent.train_rtrl`
     - :doc:`/api/gallery/recurrent/simple_rnns/plot_23_rtrl`
   * - Fit only the readout of a random network
     - :func:`~generativeaikit.recurrent.echo_state_reservoir`, :func:`~generativeaikit.recurrent.reservoir_states`, :func:`~generativeaikit.recurrent.ridge_readout`
     - :doc:`/api/gallery/recurrent/simple_rnns/plot_24_echo_state`
   * - See gradients vanish or explode
     - :func:`~generativeaikit.recurrent.jacobian_norms`
     - :doc:`/api/gallery/recurrent/simple_rnns/plot_05_vanishing_gradients`
   * - Label a sequence from both directions
     - :class:`~generativeaikit.recurrent.BidirectionalNet`
     - :doc:`/api/gallery/recurrent/gated_rnns/plot_26_bidirectional`
   * - Map one sequence to another
     - :class:`~generativeaikit.recurrent.Seq2Seq`
     - :doc:`/api/gallery/recurrent/gated_rnns/plot_09_seq2seq`
   * - Recall stored patterns
     - :func:`~generativeaikit.recurrent.hopfield_recall`, :func:`~generativeaikit.recurrent.modern_retrieve`
     - :doc:`/api/gallery/recurrent/memories/plot_01_hopfield`
   * - Predict how many patterns a Hopfield network holds
     - :func:`~generativeaikit.recurrent.critical_load`, :func:`~generativeaikit.recurrent.ags_overlap`
     - :doc:`/api/gallery/recurrent/memories/plot_21_hopfield_theory`
   * - Store more patterns than neurons
     - :func:`~generativeaikit.recurrent.dense_recall`
     - :doc:`/api/gallery/recurrent/memories/plot_22_dense_memory`
   * - Write attention as a recurrence
     - :func:`~generativeaikit.recurrent.linear_attention_recurrent`, :func:`~generativeaikit.recurrent.linear_attention_parallel`
     - :doc:`/api/gallery/recurrent/linear_memories/plot_10_linear_attention`
   * - Build a state-space model
     - :func:`~generativeaikit.recurrent.hippo_legs`, :func:`~generativeaikit.recurrent.ssm_kernel`, :func:`~generativeaikit.recurrent.ssm_convolution`
     - :doc:`/api/gallery/recurrent/state_spaces/plot_13_s4`
   * - Select what the state keeps (Mamba)
     - :func:`~generativeaikit.recurrent.selective_scan`
     - :doc:`/api/gallery/recurrent/state_spaces/plot_16_mamba`
   * - Compare how many pairs models recall
     - :func:`~generativeaikit.recurrent.recall_vs_pairs`
     - :doc:`/api/gallery/recurrent/linear_memories/plot_12_delta_rule`

Everything else: :doc:`API reference </api/recurrent>` · :doc:`examples </api/gallery/recurrent/index>` · :doc:`exercises </exercises/recurrent>`.
