generativeaikit: Learn How Language Models Work in NumPy
========================================================

.. include:: /_generated/vars.rst

**generativeaikit** is a teaching toolkit for language models and generative AI,
spanning |num_subpackages| subpackages -- from n-grams and tokenizers to
attention, diffusion, scaling laws, alignment, reasoning and interpretability --
under one small, typed API. It's built for students working through a course,
curious learners who want to see what is inside a language model, and educators
building a demonstration. Every model is written from scratch in NumPy, on a
tape-based autodiff engine whose gradients are checked against finite
differences, and is small enough to train on a laptop in seconds.

.. image:: _static/images/readme_hero.png
   :alt: DDPM samples on a ring of Gaussians, the attention pattern of an induction head, and grokking on modular addition, all drawn with generativeaikit
   :width: 100%

Every idea is followed from its history and mathematics to code you can run:
public functions carry CI-checked examples, and each subpackage's
:doc:`history </history/index>` page traces the breakthroughs behind it, from
Markov's 1913 chains of letters to reinforcement learning from verifiable rewards,
each one linked to the code and the gallery experiment that reproduce it. Every
panel below is drawn by one of those gallery experiments.

- :mod:`generativeaikit.neural` -- tape-based autodiff, layers, optimizers, a seeded training loop and the reference TinyGPT

  .. image:: _static/images/readme_neural.png
     :alt: A hidden layer solving XOR, a 32-unit network approximating a 2D target, and gradients through plain and residual deep networks
     :width: 100%

- :mod:`generativeaikit.ngrams` -- Markov chains, smoothing and back-off, perplexity, and the count-based models before neural ones

  .. image:: _static/images/readme_ngrams.png
     :alt: Zipf's law in Shakespeare, the entropy of English letters against context length, and trigram perplexity for seven smoothing methods
     :width: 100%

- :mod:`generativeaikit.tokens` -- byte-pair encoding, WordPiece, unigram and byte-level tokenizers, and word embeddings

  .. image:: _static/images/readme_tokens.png
     :alt: Tokens per word against BPE merges, word-analogy ranks for three embeddings, and bytes per patch for entropy patching
     :width: 100%

- :mod:`generativeaikit.attention` -- additive and dot-product attention, multi-head attention, positional encodings and the transformer block

  .. image:: _static/images/readme_attention.png
     :alt: Why dot products are scaled, the relative-position score of rotary embeddings, and attention mass sinking onto the first token
     :width: 100%

- :mod:`generativeaikit.recurrent` -- Hopfield memories, backpropagation through time, LSTMs, GRUs, linear attention and state-space layers

  .. image:: _static/images/readme_recurrent.png
     :alt: Hopfield recall collapsing near its capacity, an LSTM learning a long-range task an Elman network cannot, and Mamba's selective scan
     :width: 100%

- :mod:`generativeaikit.autoencoders` -- Boltzmann machines, linear and deep autoencoders, VAEs and discrete latent codes

  .. image:: _static/images/readme_autoencoders.png
     :alt: A VAE's decoded latent grid, VQ-VAE reconstructions of digits, and a masked autoencoder filling hidden patches
     :width: 100%

- :mod:`generativeaikit.adversarial` -- GANs on toy distributions, mode collapse, Wasserstein critics and conditional generators

  .. image:: _static/images/readme_adversarial.png
     :alt: A GAN covering eight Gaussian modes, a collapsed GAN stuck between modes, and StyleGAN samples with minibatch standard deviation
     :width: 100%

- :mod:`generativeaikit.flows` -- coupling and autoregressive flows, exact likelihoods, continuous flows and flow matching

  .. image:: _static/images/readme_flows.png
     :alt: A RealNVP density on two moons, a flow-matching vector field, and straighter paths after rectifying a flow
     :width: 100%

- :mod:`generativeaikit.diffusion` -- score matching, DDPM, DDIM and SDE samplers, guidance, latent diffusion and diffusion language models

  .. image:: _static/images/readme_diffusion.png
     :alt: DDPM samples on a ring of Gaussians, probability-flow ODE paths, and images generated with classifier-free guidance
     :width: 100%

- :mod:`generativeaikit.multimodal` -- contrastive image-text pairs, captioning, vision transformers and text-to-image generation on synthetic shapes

  .. image:: _static/images/readme_multimodal.png
     :alt: CLIP's image-caption similarity matrix, ViT accuracy with and without positions, and WaveNet-generated tones
     :width: 100%

- :mod:`generativeaikit.pretraining` -- next-token and masked objectives, learning-rate schedules, μP and data mixtures

  .. image:: _static/images/readme_pretraining.png
     :alt: Masked against left-to-right objectives, warmup-stable-decay against cosine schedules, and a learning rate that transfers across widths under μP
     :width: 100%

- :mod:`generativeaikit.scaling` -- power laws in parameters, data and compute, compute-optimal allocation and double descent

  .. image:: _static/images/readme_scaling.png
     :alt: Kaplan's loss surface in parameters and data, Chinchilla isoFLOP slices, and double descent in random features
     :width: 100%

- :mod:`generativeaikit.alignment` -- reward models from preferences, RLHF, DPO and reinforcement learning from verifiable rewards

  .. image:: _static/images/readme_alignment.png
     :alt: Bradley-Terry strengths recovered from duels, and proxy against gold reward under best-of-n and PPO showing reward overoptimization
     :width: 100%

- :mod:`generativeaikit.decoding` -- greedy and beam search, temperature, top-k and nucleus sampling, speculative decoding and watermarks

  .. image:: _static/images/readme_decoding.png
     :alt: Top-k against nucleus truncation, wider beams finding better sequences, and the detection z-scores of a green-list watermark
     :width: 100%

- :mod:`generativeaikit.efficiency` -- pruning, quantization to ternary weights, distillation, mixtures of experts, LoRA and FlashAttention

  .. image:: _static/images/readme_efficiency.png
     :alt: Training a ternary BitNet, the memory traffic saved by FlashAttention, and LoRA fine-tuning at several ranks
     :width: 100%

- :mod:`generativeaikit.reasoning` -- scratchpads and chain of thought, self-consistency, tree search and verifiers, on synthetic arithmetic

  .. image:: _static/images/readme_reasoning.png
     :alt: Chain-of-thought prompting on two-digit addition, self-consistency over sampled paths, and UCT finding winning moves
     :width: 100%

- :mod:`generativeaikit.tools` -- sparse and dense retrieval, nearest-neighbour search, retrieval-augmented generation and simulated agents

  .. image:: _static/images/readme_tools.png
     :alt: BM25 against TF-IDF retrieval, HNSW against LSH recall, and accuracy lost in the middle of a long context
     :width: 100%

- :mod:`generativeaikit.interpretability` -- attribution, probes, induction heads, activation patching, superposition and sparse autoencoders

  .. image:: _static/images/readme_interpretability.png
     :alt: An induction head's attention pattern, five features stored in two dimensions by superposition, and grokking on modular addition
     :width: 100%

- :mod:`generativeaikit.evaluation` -- perplexity and calibration, text metrics, generative-model metrics and ratings from comparisons

  .. image:: _static/images/readme_evaluation.png
     :alt: A reliability diagram before temperature scaling, Elo ratings over many games, and precision-recall curves for distributions
     :width: 100%

.. important::

   This is teaching software, and **everything runs offline**: no API calls, no
   downloaded weights, no network access. Tiny models reproduce mechanisms and
   qualitative curves, not fluent output. For production work, use the
   dedicated tools (`PyTorch <https://pytorch.org/>`__,
   `JAX <https://docs.jax.dev/>`__,
   `Hugging Face Transformers <https://huggingface.co/docs/transformers>`__
   and the like) directly.

Install
-------

.. code-block:: bash

   pip install generativeaikit            # NumPy only
   pip install "generativeaikit[plot]"    # adds Matplotlib for the visualizers

``import generativeaikit`` loads NumPy and never Matplotlib. :doc:`/contributing` covers
development.

New to the topic? Begin with :doc:`/start_here` and :doc:`/quickstart` (also a
`notebook <https://colab.research.google.com/github/cpoli/generativeaikit/blob/main/notebooks/quickstart.ipynb>`__
that runs in Colab), keep the :doc:`/glossary` nearby, and follow the
:doc:`tutorials </tutorials/index>` with their :doc:`exercises </exercises/index>`.
Going on to PyTorch or JAX? :doc:`/frameworks/index` shows the kit's code beside theirs.

Train a 25k-parameter GPT on Shakespeare in a few seconds:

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

.. toctree::
   :maxdepth: 2
   :caption: Subpackages
   :hidden:

   subpackages/index

.. toctree::
   :maxdepth: 2
   :caption: History
   :hidden:

   history/index

.. toctree::
   :maxdepth: 2
   :caption: Examples
   :hidden:

   examples/index

.. toctree::
   :maxdepth: 2
   :caption: Learn
   :hidden:

   tutorials/index
   exercises/index
   frameworks/index

.. toctree::
   :maxdepth: 2
   :caption: API
   :hidden:

   api/index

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
