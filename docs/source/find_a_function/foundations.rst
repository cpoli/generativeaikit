Foundations
===========

Networks and training, language models made of counts, tokenizers and word vectors, and the datasets every example uses.

generativeaikit.neural
----------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Differentiate through an expression
     - :class:`~generativeaikit.neural.Tensor`
     - :doc:`/api/gallery/neural/foundations/plot_06_reverse_mode`
   * - Check a gradient against finite differences
     - :func:`~generativeaikit.neural.gradcheck`
     - :doc:`/api/gallery/neural/foundations/plot_06_reverse_mode`
   * - Build a network from layers
     - :class:`~generativeaikit.neural.Module`, :class:`~generativeaikit.neural.Linear`, :class:`~generativeaikit.neural.MLP`, :class:`~generativeaikit.neural.Conv2d`
     - :doc:`/api/gallery/neural/foundations/plot_09_convolution`
   * - Build a small GPT
     - :class:`~generativeaikit.neural.TinyGPT`, :class:`~generativeaikit.neural.GPTConfig`
     - :doc:`/tutorials/tiny_gpt`
   * - Train any model on batches
     - :func:`~generativeaikit.neural.train`
     - :doc:`/quickstart`
   * - Choose an optimizer
     - :class:`~generativeaikit.neural.SGD`, :class:`~generativeaikit.neural.Adam`, :class:`~generativeaikit.neural.AdamW`
     - :doc:`/api/gallery/neural/deep/plot_19_adamw`
   * - Schedule the learning rate
     - :func:`~generativeaikit.neural.cosine`, :func:`~generativeaikit.neural.linear_warmup`
     - :doc:`/api/gallery/pretraining/schedules/plot_02_sgdr`
   * - Clip gradients
     - :func:`~generativeaikit.neural.clip_grad_norm`
     - :doc:`/api/gallery/neural/deep/plot_24_gradient_clipping`
   * - Initialize weights
     - :func:`~generativeaikit.neural.he_normal`, :func:`~generativeaikit.neural.xavier_normal`
     - :doc:`/api/gallery/neural/deep/plot_22_he_initialization`
   * - Compute a classification loss
     - :func:`~generativeaikit.neural.cross_entropy`
     - :doc:`/api/gallery/neural/foundations/plot_07_backprop_encoder`

Everything else: :doc:`API reference </api/neural>` · :doc:`examples </api/gallery/neural/index>` · :doc:`exercises </exercises/neural>`.

generativeaikit.ngrams
----------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Count n-grams and estimate probabilities
     - :func:`~generativeaikit.ngrams.count_ngrams`, :func:`~generativeaikit.ngrams.maximum_likelihood`
     - :doc:`/api/gallery/ngrams/information/plot_01_markov_chains`
   * - Give unseen words a probability
     - :func:`~generativeaikit.ngrams.additive`, :func:`~generativeaikit.ngrams.good_turing`, :func:`~generativeaikit.ngrams.katz`, :func:`~generativeaikit.ngrams.kneser_ney`
     - :doc:`/api/gallery/ngrams/smoothing/plot_08_katz_backoff`
   * - Discount counts for a lower order
     - :func:`~generativeaikit.ngrams.absolute_discounting`, :func:`~generativeaikit.ngrams.witten_bell`
     - :doc:`/api/gallery/ngrams/smoothing/plot_19_absolute_discounting`
   * - Compare smoothing methods
     - :func:`~generativeaikit.ngrams.compare_smoothing`
     - :doc:`/api/gallery/ngrams/smoothing/plot_13_chen_goodman`
   * - Measure perplexity
     - :func:`~generativeaikit.ngrams.perplexity`
     - :doc:`/api/gallery/ngrams/information/plot_06_perplexity`
   * - Generate text from counts
     - :func:`~generativeaikit.ngrams.generate`
     - :doc:`/api/gallery/ngrams/information/plot_02_shannon_approximations`
   * - Estimate the entropy of English
     - :func:`~generativeaikit.ngrams.shannon_bounds`, :func:`~generativeaikit.ngrams.ngram_entropies`
     - :doc:`/api/gallery/ngrams/information/plot_04_shannon_entropy`
   * - Fit Zipf's law
     - :func:`~generativeaikit.ngrams.zipf_fit`
     - :doc:`/api/gallery/ngrams/information/plot_03_zipf_law`
   * - Group words into classes
     - :func:`~generativeaikit.ngrams.brown_clusters`
     - :doc:`/api/gallery/ngrams/classes/plot_11_brown_clusters`
   * - Train a neural n-gram model
     - :func:`~generativeaikit.ngrams.train_nplm`
     - :doc:`/api/gallery/ngrams/classes/plot_14_bengio_nplm`
   * - Compress text with an adaptive model
     - :func:`~generativeaikit.ngrams.ppm_code_lengths`
     - :doc:`/api/gallery/ngrams/smoothing/plot_20_ppm_witten_bell`
   * - Correct noisy text with a language model
     - :func:`~generativeaikit.ngrams.spelling_candidates`, :func:`~generativeaikit.ngrams.noisy_channel_decode`
     - :doc:`/api/gallery/ngrams/speech/plot_21_noisy_channel`
   * - Combine overlapping features
     - :func:`~generativeaikit.ngrams.train_maxent`
     - :doc:`/api/gallery/ngrams/speech/plot_22_maximum_entropy`
   * - Adapt a model to recent words
     - :func:`~generativeaikit.ngrams.cache_probabilities`
     - :doc:`/api/gallery/ngrams/speech/plot_23_cache_model`
   * - Use matches of any length
     - :func:`~generativeaikit.ngrams.infinigram`
     - :doc:`/api/gallery/ngrams/suffix_arrays/plot_17_infinigram`

Everything else: :doc:`API reference </api/ngrams>` · :doc:`examples </api/gallery/ngrams/index>` · :doc:`exercises </exercises/ngrams>`.

generativeaikit.tokens
----------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Train a BPE tokenizer
     - :func:`~generativeaikit.tokens.train_bpe`, :func:`~generativeaikit.tokens.train_byte_bpe`
     - :doc:`/api/gallery/tokens/subwords/plot_03_sennrich_bpe`
   * - Train another kind of tokenizer
     - :func:`~generativeaikit.tokens.train_wordpiece`, :func:`~generativeaikit.tokens.train_unigram`, :func:`~generativeaikit.tokens.train_sentencepiece`
     - :doc:`/api/gallery/tokens/subwords/plot_02_wordpiece`
   * - Measure how well a tokenizer compresses
     - :func:`~generativeaikit.tokens.bytes_per_token`
     - :doc:`/api/gallery/tokens/subwords/plot_08_byt5_bytes`
   * - Find undertrained tokens
     - :func:`~generativeaikit.tokens.glitch_report`
     - :doc:`/api/gallery/tokens/subwords/plot_09_glitch_tokens`
   * - Learn word vectors
     - :func:`~generativeaikit.tokens.train_word2vec`, :func:`~generativeaikit.tokens.train_glove`, :func:`~generativeaikit.tokens.train_fasttext`
     - :doc:`/api/gallery/tokens/embeddings/plot_04_word2vec`
   * - Get word vectors from counts
     - :func:`~generativeaikit.tokens.lsa`, :func:`~generativeaikit.tokens.ppmi_embeddings`
     - :doc:`/api/gallery/tokens/embeddings/plot_02_lsa`
   * - Solve word analogies
     - :func:`~generativeaikit.tokens.analogy`
     - :doc:`/api/gallery/tokens/embeddings/plot_06_glove`
   * - Find a bias direction in word vectors
     - :func:`~generativeaikit.tokens.bias_direction`
     - :doc:`/api/gallery/tokens/embeddings/plot_07_debiasing`
   * - Compare what a text costs in several languages
     - :func:`~generativeaikit.tokens.tokenization_premium`
     - :doc:`/api/gallery/tokens/subwords/plot_11_tokenization_premium`
   * - Split numbers into groups of digits
     - :func:`~generativeaikit.tokens.group_digits`, :func:`~generativeaikit.tokens.chunk_predictability`
     - :doc:`/api/gallery/tokens/subwords/plot_12_digit_grouping`
   * - Avoid a softmax over the whole vocabulary
     - :func:`~generativeaikit.tokens.train_output_layer`, :func:`~generativeaikit.tokens.huffman_tree`, :func:`~generativeaikit.tokens.nce_loss`
     - :doc:`/api/gallery/tokens/embeddings/plot_09_hierarchical_softmax`
   * - See which matrix word2vec factorizes
     - :func:`~generativeaikit.tokens.shifted_pmi`, :func:`~generativeaikit.tokens.factorize_sgns`
     - :doc:`/api/gallery/tokens/embeddings/plot_12_sgns_factorization`
   * - Translate words with a small dictionary
     - :func:`~generativeaikit.tokens.fit_translation`, :func:`~generativeaikit.tokens.translate`
     - :doc:`/api/gallery/tokens/embeddings/plot_11_translation`
   * - Learn one vector per document
     - :func:`~generativeaikit.tokens.paragraph_vectors`
     - :doc:`/api/gallery/tokens/embeddings/plot_13_paragraph_vectors`
   * - Train sentence vectors on labelled pairs
     - :func:`~generativeaikit.tokens.train_siamese`, :func:`~generativeaikit.tokens.mean_pool`
     - :doc:`/api/gallery/tokens/embeddings/plot_16_sentence_bert`
   * - Give a word a vector that depends on its sentence
     - :func:`~generativeaikit.tokens.train_bilm`, :func:`~generativeaikit.tokens.scalar_mix`
     - :doc:`/api/gallery/tokens/embeddings/plot_15_elmo`
   * - Share the input and output embeddings
     - :func:`~generativeaikit.tokens.train_language_model`
     - :doc:`/api/gallery/tokens/embeddings/plot_14_weight_tying`

Everything else: :doc:`API reference </api/tokens>` · :doc:`examples </api/gallery/tokens/index>` · :doc:`exercises </exercises/tokens>`.

generativeaikit.datasets
------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Load text and cut it into batches
     - :func:`~generativeaikit.datasets.shakespeare`, :func:`~generativeaikit.datasets.batches`
     - :doc:`/quickstart`
   * - Turn characters into ids
     - :class:`~generativeaikit.datasets.CharTokenizer`
     - :doc:`/api/gallery/recurrent/simple_rnns/plot_07_rnnlm`
   * - Draw points from a 2D distribution
     - :func:`~generativeaikit.datasets.gaussian_mixture`, :func:`~generativeaikit.datasets.moons`, :func:`~generativeaikit.datasets.checkerboard`, :func:`~generativeaikit.datasets.spirals`
     - :doc:`/api/gallery/diffusion/sampling/plot_06_ddpm`
   * - Draw small images
     - :func:`~generativeaikit.datasets.digits`, :func:`~generativeaikit.datasets.shapes`
     - :doc:`/api/gallery/neural/foundations/plot_09_convolution`
   * - Get problems with a checkable answer
     - :func:`~generativeaikit.datasets.arithmetic`, :func:`~generativeaikit.datasets.verify`
     - :doc:`/api/gallery/alignment/rlvr/plot_15_rlvr`
   * - Get sequences that test memory or copying
     - :func:`~generativeaikit.datasets.induction`, :func:`~generativeaikit.datasets.associative_recall`, :func:`~generativeaikit.datasets.sequence_task`
     - :doc:`/api/gallery/interpretability/circuits/plot_11_induction_heads`
   * - Get sequences with a grammar
     - :func:`~generativeaikit.datasets.dyck`, :func:`~generativeaikit.datasets.toy_pcfg`
     - :doc:`/api/gallery/diffusion/text/plot_11_d3pm`
   * - Get the full modular addition table
     - :func:`~generativeaikit.datasets.modular_addition`
     - :doc:`/api/gallery/scaling/phenomena/plot_10_grokking`

Everything else: :doc:`API reference </api/datasets>`.
