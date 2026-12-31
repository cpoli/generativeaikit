generativeaikit: Learn How Language Models Work in NumPy
========================================================

.. toctree::
   :hidden:

   Get started <getting_started/index>
   Learn <learn/index>
   Subpackages <subpackages/index>
   Find a function <find_a_function/index>
   Examples <examples/index>
   History <history/index>
   API <api/index>
   About <about>

.. include:: /_generated/vars.rst

**Build language models and generative AI from scratch, small enough to read, train
and take apart on a laptop.** |num_subpackages| subpackages go from n-grams and
tokenizers to attention, diffusion, alignment, reasoning and interpretability, in
plain NumPy.

.. code-block:: bash

   pip install "generativeaikit[plot]"

.. grid:: auto
   :gutter: 2

   .. grid-item::

      .. button-ref:: getting_started/index
         :ref-type: doc
         :color: primary

         Get started

   .. grid-item::

      .. button-ref:: examples/index
         :ref-type: doc
         :color: primary
         :outline:

         Browse the examples

   .. grid-item::

      .. button-ref:: history/index
         :ref-type: doc
         :color: primary
         :outline:

         Read the history

.. image:: _static/images/readme_hero.png
   :alt: DDPM samples on a ring of Gaussians, the attention pattern of an induction head, and grokking on modular addition, all drawn with generativeaikit
   :width: 100%

Train a first GPT
-----------------

This trains a 25k-parameter GPT on Shakespeare in a few seconds. The loss starts at a
blind guess over 84 characters and falls to about half of that.

.. code-block:: python

   from generativeaikit import datasets, neural as nn

   text = datasets.shakespeare("train")
   tok = datasets.CharTokenizer.from_text(text)
   model = nn.TinyGPT.from_config(nn.TINY_25K, seed=0)
   batches = datasets.batches(tok.encode(text), context=32, batch=16, seed=0)
   result = nn.train(
       model,
       batches,
       lambda m, b: m.loss(b.x, b.y),
       nn.AdamW(model.parameters(), lr=3e-3),
       steps=500,
       seed=0,
   )
   print(f"{result.losses[0]:.2f} -> {result.losses[-1]:.2f}")  # 4.44 -> 2.39

The :doc:`quickstart` goes on from here. To run it without installing anything, open
the `quickstart notebook in Colab
<https://colab.research.google.com/github/cpoli/generativeaikit/blob/main/notebooks/quickstart.ipynb>`__.

.. important::

   This is teaching software, and **everything runs offline**: no API calls, no
   downloaded weights, no network access. Tiny models reproduce mechanisms and
   qualitative curves, not fluent output. For production work, use the
   dedicated tools (`PyTorch <https://pytorch.org/>`__,
   `JAX <https://docs.jax.dev/>`__,
   `Hugging Face Transformers <https://huggingface.co/docs/transformers>`__
   and the like) directly.

Where to start
--------------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: I am new to language models
      :link: start_here
      :link-type: doc

      The ideas in plain words, with nothing to install.

   .. grid-item-card:: I want to learn by doing
      :link: learn/index
      :link-type: doc

      Tutorials, and exercises with worked solutions.

   .. grid-item-card:: I know what I want to compute
      :link: find_a_function/index
      :link-type: doc

      Tables from the task to the function and an example.

   .. grid-item-card:: I use PyTorch or JAX
      :link: frameworks/index
      :link-type: doc

      The kit's code beside theirs.

   .. grid-item-card:: I want a script to adapt
      :link: examples/index
      :link-type: doc

      Runnable examples, each with its figure and its checks.

   .. grid-item-card:: I need the details of a function
      :link: api/index
      :link-type: doc

      Every public class and function.

History of language models and generative AI
--------------------------------------------

Each page follows one subject through its breakthroughs. Every breakthrough links to
the code and to an example that reproduces it.

.. include:: /_generated/grid_history.rst

Subpackages
-----------

Every panel is drawn by an example of the gallery.

- :mod:`generativeaikit.neural` -- tape-based autodiff, layers, optimizers, a seeded training loop and the reference TinyGPT

  .. image:: _static/images/readme_neural.png
     :alt: A hidden layer solving XOR, a 32-unit network approximating a 2D target, and gradients through plain and residual deep networks
     :width: 100%

  :doc:`Overview </_generated/subpackages/neural>` · :doc:`History </history/neural_breakthroughs>` · :doc:`Examples </api/gallery/neural/index>`

- :mod:`generativeaikit.ngrams` -- Markov chains, smoothing and back-off, perplexity, and the count-based models before neural ones

  .. image:: _static/images/readme_ngrams.png
     :alt: Zipf's law in Shakespeare, the entropy of English letters against context length, and trigram perplexity for seven smoothing methods
     :width: 100%

  :doc:`Overview </_generated/subpackages/ngrams>` · :doc:`History </history/ngrams_breakthroughs>` · :doc:`Examples </api/gallery/ngrams/index>`

- :mod:`generativeaikit.tokens` -- byte-pair encoding, WordPiece, unigram and byte-level tokenizers, and word embeddings

  .. image:: _static/images/readme_tokens.png
     :alt: Tokens per word against BPE merges, word-analogy ranks for three embeddings, and bytes per patch for entropy patching
     :width: 100%

  :doc:`Overview </_generated/subpackages/tokens>` · :doc:`History </history/tokens_breakthroughs>` · :doc:`Examples </api/gallery/tokens/index>`

- :mod:`generativeaikit.attention` -- additive and dot-product attention, multi-head attention, positional encodings and the transformer block

  .. image:: _static/images/readme_attention.png
     :alt: Why dot products are scaled, the relative-position score of rotary embeddings, and attention mass sinking onto the first token
     :width: 100%

  :doc:`Overview </_generated/subpackages/attention>` · :doc:`History </history/attention_breakthroughs>` · :doc:`Examples </api/gallery/attention/index>`

- :mod:`generativeaikit.recurrent` -- Hopfield memories, backpropagation through time, LSTMs, GRUs, linear attention and state-space layers

  .. image:: _static/images/readme_recurrent.png
     :alt: Hopfield recall collapsing near its capacity, an LSTM learning a long-range task an Elman network cannot, and Mamba's selective scan
     :width: 100%

  :doc:`Overview </_generated/subpackages/recurrent>` · :doc:`History </history/recurrent_breakthroughs>` · :doc:`Examples </api/gallery/recurrent/index>`

- :mod:`generativeaikit.autoencoders` -- Boltzmann machines, linear and deep autoencoders, VAEs and discrete latent codes

  .. image:: _static/images/readme_autoencoders.png
     :alt: A VAE's decoded latent grid, VQ-VAE reconstructions of digits, and a masked autoencoder filling hidden patches
     :width: 100%

  :doc:`Overview </_generated/subpackages/autoencoders>` · :doc:`History </history/autoencoders_breakthroughs>` · :doc:`Examples </api/gallery/autoencoders/index>`

- :mod:`generativeaikit.adversarial` -- GANs on toy distributions, mode collapse, Wasserstein critics and conditional generators

  .. image:: _static/images/readme_adversarial.png
     :alt: A GAN covering eight Gaussian modes, a collapsed GAN stuck between modes, and StyleGAN samples with minibatch standard deviation
     :width: 100%

  :doc:`Overview </_generated/subpackages/adversarial>` · :doc:`History </history/adversarial_breakthroughs>` · :doc:`Examples </api/gallery/adversarial/index>`

- :mod:`generativeaikit.flows` -- coupling and autoregressive flows, exact likelihoods, continuous flows and flow matching

  .. image:: _static/images/readme_flows.png
     :alt: A RealNVP density on two moons, a flow-matching vector field, and straighter paths after rectifying a flow
     :width: 100%

  :doc:`Overview </_generated/subpackages/flows>` · :doc:`History </history/flows_breakthroughs>` · :doc:`Examples </api/gallery/flows/index>`

- :mod:`generativeaikit.diffusion` -- score matching, DDPM, DDIM and SDE samplers, guidance, latent diffusion and diffusion language models

  .. image:: _static/images/readme_diffusion.png
     :alt: DDPM samples on a ring of Gaussians, probability-flow ODE paths, and images generated with classifier-free guidance
     :width: 100%

  :doc:`Overview </_generated/subpackages/diffusion>` · :doc:`History </history/diffusion_breakthroughs>` · :doc:`Examples </api/gallery/diffusion/index>`

- :mod:`generativeaikit.multimodal` -- contrastive image-text pairs, captioning, vision transformers and text-to-image generation on synthetic shapes

  .. image:: _static/images/readme_multimodal.png
     :alt: CLIP's image-caption similarity matrix, ViT accuracy with and without positions, and WaveNet-generated tones
     :width: 100%

  :doc:`Overview </_generated/subpackages/multimodal>` · :doc:`History </history/multimodal_breakthroughs>` · :doc:`Examples </api/gallery/multimodal/index>`

- :mod:`generativeaikit.pretraining` -- next-token and masked objectives, learning-rate schedules, μP and data mixtures

  .. image:: _static/images/readme_pretraining.png
     :alt: Masked against left-to-right objectives, warmup-stable-decay against cosine schedules, and a learning rate that transfers across widths under μP
     :width: 100%

  :doc:`Overview </_generated/subpackages/pretraining>` · :doc:`History </history/pretraining_breakthroughs>` · :doc:`Examples </api/gallery/pretraining/index>`

- :mod:`generativeaikit.scaling` -- power laws in parameters, data and compute, compute-optimal allocation and double descent

  .. image:: _static/images/readme_scaling.png
     :alt: Kaplan's loss surface in parameters and data, Chinchilla isoFLOP slices, and double descent in random features
     :width: 100%

  :doc:`Overview </_generated/subpackages/scaling>` · :doc:`History </history/scaling_breakthroughs>` · :doc:`Examples </api/gallery/scaling/index>`

- :mod:`generativeaikit.alignment` -- reward models from preferences, RLHF, DPO and reinforcement learning from verifiable rewards

  .. image:: _static/images/readme_alignment.png
     :alt: Bradley-Terry strengths recovered from duels, and proxy against gold reward under best-of-n and PPO showing reward overoptimization
     :width: 100%

  :doc:`Overview </_generated/subpackages/alignment>` · :doc:`History </history/alignment_breakthroughs>` · :doc:`Examples </api/gallery/alignment/index>`

- :mod:`generativeaikit.decoding` -- greedy and beam search, temperature, top-k and nucleus sampling, speculative decoding and watermarks

  .. image:: _static/images/readme_decoding.png
     :alt: Top-k against nucleus truncation, wider beams finding better sequences, and the detection z-scores of a green-list watermark
     :width: 100%

  :doc:`Overview </_generated/subpackages/decoding>` · :doc:`History </history/decoding_breakthroughs>` · :doc:`Examples </api/gallery/decoding/index>`

- :mod:`generativeaikit.efficiency` -- pruning, quantization to ternary weights, distillation, mixtures of experts, LoRA and FlashAttention

  .. image:: _static/images/readme_efficiency.png
     :alt: Training a ternary BitNet, the memory traffic saved by FlashAttention, and LoRA fine-tuning at several ranks
     :width: 100%

  :doc:`Overview </_generated/subpackages/efficiency>` · :doc:`History </history/efficiency_breakthroughs>` · :doc:`Examples </api/gallery/efficiency/index>`

- :mod:`generativeaikit.reasoning` -- scratchpads and chain of thought, self-consistency, tree search and verifiers, on synthetic arithmetic

  .. image:: _static/images/readme_reasoning.png
     :alt: Chain-of-thought prompting on two-digit addition, self-consistency over sampled paths, and UCT finding winning moves
     :width: 100%

  :doc:`Overview </_generated/subpackages/reasoning>` · :doc:`History </history/reasoning_breakthroughs>` · :doc:`Examples </api/gallery/reasoning/index>`

- :mod:`generativeaikit.tools` -- sparse and dense retrieval, nearest-neighbour search, retrieval-augmented generation and simulated agents

  .. image:: _static/images/readme_tools.png
     :alt: BM25 against TF-IDF retrieval, HNSW against LSH recall, and accuracy lost in the middle of a long context
     :width: 100%

  :doc:`Overview </_generated/subpackages/tools>` · :doc:`History </history/tools_breakthroughs>` · :doc:`Examples </api/gallery/tools/index>`

- :mod:`generativeaikit.interpretability` -- attribution, probes, induction heads, activation patching, superposition and sparse autoencoders

  .. image:: _static/images/readme_interpretability.png
     :alt: An induction head's attention pattern, five features stored in two dimensions by superposition, and grokking on modular addition
     :width: 100%

  :doc:`Overview </_generated/subpackages/interpretability>` · :doc:`History </history/interpretability_breakthroughs>` · :doc:`Examples </api/gallery/interpretability/index>`

- :mod:`generativeaikit.evaluation` -- perplexity and calibration, text metrics, generative-model metrics and ratings from comparisons

  .. image:: _static/images/readme_evaluation.png
     :alt: A reliability diagram before temperature scaling, Elo ratings over many games, and precision-recall curves for distributions
     :width: 100%

  :doc:`Overview </_generated/subpackages/evaluation>` · :doc:`History </history/evaluation_breakthroughs>` · :doc:`Examples </api/gallery/evaluation/index>`

.. rubric:: Related toolkits

Sibling Python toolkits for learning and teaching, built the same way:

- `blockchainkit <https://cpoli.github.io/blockchainkit/>`__ -- cryptography and blockchains
- `chemistrykit <https://cpoli.github.io/chemistrykit/>`__ -- computational chemistry
- `cybersecuritykit <https://cpoli.github.io/cybersecuritykit/>`__ -- cybersecurity
- `earthsciencekit <https://cpoli.github.io/earthsciencekit/>`__ -- Earth-system science
- `engineeringkit <https://cpoli.github.io/engineeringkit/>`__ -- computational engineering
- `financialkit <https://cpoli.github.io/financialkit/>`__ -- quantitative finance
- `mathematicskit <https://cpoli.github.io/mathematicskit/>`__ -- computational mathematics
- `physicskit <https://cpoli.github.io/physicskit/>`__ -- computational physics
- `tbkit <https://cpoli.github.io/tbkit/>`__ -- tight-binding models, band topology and quantum transport
