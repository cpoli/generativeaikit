<p align="center">
  <img src="https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/generativeaikit_logo.png" alt="generativeaikit logo" width="180">
</p>

# generativeaikit

| | |
|:--|:-:|
| Package | [![PyPI version](https://badgen.net/pypi/v/generativeaikit)](https://pypi.org/project/generativeaikit/) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25680189.svg)](https://doi.org/10.5281/zenodo.25680189) |
| Quality | [![License](https://img.shields.io/github/license/cpoli/generativeaikit)](https://github.com/cpoli/generativeaikit/blob/main/LICENSE) [![CI](https://github.com/cpoli/generativeaikit/actions/workflows/ci.yml/badge.svg)](https://github.com/cpoli/generativeaikit/actions/workflows/ci.yml) [![Coverage](https://badgen.net/badge/coverage/100%25/green)](#development) |
| Documentation | [![Docs](https://badgen.net/badge/docs/cpoli.github.io%2Fgenerativeaikit/blue)](https://cpoli.github.io/generativeaikit/) |
| Code style | [![Ruff](https://badgen.net/badge/code%20style/ruff/purple)](https://github.com/astral-sh/ruff) |
| Try it online | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cpoli/generativeaikit/blob/main/notebooks/quickstart.ipynb) |

**Language models and generative AI, built from scratch in NumPy.**
generativeaikit is a Python toolkit for learning and teaching how language models and
generative models work, from n-grams and tokenizers to attention, diffusion,
scaling laws, alignment, reasoning and interpretability. Each idea is followed
from its history and mathematics to a small, typed implementation on generativeaikit's
own autodiff engine, a figure, and an experiment you can change.

![DDPM samples on a ring of Gaussians, the attention pattern of an induction head, and grokking on modular addition, all drawn with generativeaikit](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_hero.png)

> **Everything runs offline.** No API calls, no downloaded weights, no network
> access. Tiny models reproduce mechanisms and qualitative curves, not fluent
> output.

## Install

```bash
pip install generativeaikit            # NumPy only
pip install "generativeaikit[plot]"    # adds Matplotlib for the visualizers
```

Train a small GPT on Shakespeare in a few seconds:

```python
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
```

The [quickstart notebook](https://github.com/cpoli/generativeaikit/blob/main/notebooks/quickstart.ipynb)
counts letters, trains this GPT, finds the heads that copy, and turns noise into
data. New to the topic? [Start here](https://cpoli.github.io/generativeaikit/start_here.html), then follow the
[tutorials](https://cpoli.github.io/generativeaikit/tutorials/index.html). Know what you want to compute?
[Find a function](https://cpoli.github.io/generativeaikit/find_a_function/index.html).

## Subpackages

| Category | Subpackages |
|:--|:--|
| Foundations | `neural`, `ngrams`, `tokens` |
| Architectures | `attention`, `recurrent` |
| Generative models | `autoencoders`, `adversarial`, `flows`, `diffusion`, `multimodal` |
| Training | `pretraining`, `scaling`, `alignment` |
| Inference and use | `decoding`, `efficiency`, `reasoning`, `tools` |
| Understanding | `interpretability`, `evaluation` |

Each name links to its history page; each figure is drawn by gallery examples.

- [`neural`](https://cpoli.github.io/generativeaikit/history/neural_breakthroughs.html): tape-based autodiff, layers, optimizers, a seeded training loop and the reference TinyGPT

  ![A hidden layer solving XOR, a 32-unit network approximating a 2D target, and gradients through plain and residual deep networks](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_neural.png)

- [`ngrams`](https://cpoli.github.io/generativeaikit/history/ngrams_breakthroughs.html): Markov chains, smoothing and back-off, perplexity, and the count-based models before neural ones

  ![Zipf's law in Shakespeare, the entropy of English letters against context length, and trigram perplexity for seven smoothing methods](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_ngrams.png)

- [`tokens`](https://cpoli.github.io/generativeaikit/history/tokens_breakthroughs.html): byte-pair encoding, WordPiece, unigram and byte-level tokenizers, and word embeddings

  ![Tokens per word against BPE merges, word-analogy ranks for three embeddings, and bytes per patch for entropy patching](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_tokens.png)

- [`attention`](https://cpoli.github.io/generativeaikit/history/attention_breakthroughs.html): additive and dot-product attention, multi-head attention, positional encodings and the transformer block

  ![Why dot products are scaled, the relative-position score of rotary embeddings, and attention mass sinking onto the first token](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_attention.png)

- [`recurrent`](https://cpoli.github.io/generativeaikit/history/recurrent_breakthroughs.html): Hopfield memories, backpropagation through time, LSTMs, GRUs, linear attention and state-space layers

  ![Hopfield recall collapsing near its capacity, an LSTM learning a long-range task an Elman network cannot, and Mamba's selective scan](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_recurrent.png)

- [`autoencoders`](https://cpoli.github.io/generativeaikit/history/autoencoders_breakthroughs.html): Boltzmann machines, linear and deep autoencoders, VAEs and discrete latent codes

  ![A VAE's decoded latent grid, VQ-VAE reconstructions of digits, and a masked autoencoder filling hidden patches](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_autoencoders.png)

- [`adversarial`](https://cpoli.github.io/generativeaikit/history/adversarial_breakthroughs.html): GANs on toy distributions, mode collapse, Wasserstein critics and conditional generators

  ![A GAN covering eight Gaussian modes, a collapsed GAN stuck between modes, and StyleGAN samples with minibatch standard deviation](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_adversarial.png)

- [`flows`](https://cpoli.github.io/generativeaikit/history/flows_breakthroughs.html): coupling and autoregressive flows, exact likelihoods, continuous flows and flow matching

  ![A RealNVP density on two moons, a flow-matching vector field, and straighter paths after rectifying a flow](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_flows.png)

- [`diffusion`](https://cpoli.github.io/generativeaikit/history/diffusion_breakthroughs.html): score matching, DDPM, DDIM and SDE samplers, guidance, latent diffusion and diffusion language models

  ![DDPM samples on a ring of Gaussians, probability-flow ODE paths, and images generated with classifier-free guidance](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_diffusion.png)

- [`multimodal`](https://cpoli.github.io/generativeaikit/history/multimodal_breakthroughs.html): contrastive image-text pairs, captioning, vision transformers and text-to-image generation on synthetic shapes

  ![CLIP's image-caption similarity matrix, ViT accuracy with and without positions, and WaveNet-generated tones](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_multimodal.png)

- [`pretraining`](https://cpoli.github.io/generativeaikit/history/pretraining_breakthroughs.html): next-token and masked objectives, learning-rate schedules, μP and data mixtures

  ![Masked against left-to-right objectives, warmup-stable-decay against cosine schedules, and a learning rate that transfers across widths under μP](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_pretraining.png)

- [`scaling`](https://cpoli.github.io/generativeaikit/history/scaling_breakthroughs.html): power laws in parameters, data and compute, compute-optimal allocation and double descent

  ![Kaplan's loss surface in parameters and data, Chinchilla isoFLOP slices, and double descent in random features](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_scaling.png)

- [`alignment`](https://cpoli.github.io/generativeaikit/history/alignment_breakthroughs.html): reward models from preferences, RLHF, DPO and reinforcement learning from verifiable rewards

  ![Bradley-Terry strengths recovered from duels, and proxy against gold reward under best-of-n and PPO showing reward overoptimization](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_alignment.png)

- [`decoding`](https://cpoli.github.io/generativeaikit/history/decoding_breakthroughs.html): greedy and beam search, temperature, top-k and nucleus sampling, speculative decoding and watermarks

  ![Top-k against nucleus truncation, wider beams finding better sequences, and the detection z-scores of a green-list watermark](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_decoding.png)

- [`efficiency`](https://cpoli.github.io/generativeaikit/history/efficiency_breakthroughs.html): pruning, quantization to ternary weights, distillation, mixtures of experts, LoRA and FlashAttention

  ![Training a ternary BitNet, the memory traffic saved by FlashAttention, and LoRA fine-tuning at several ranks](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_efficiency.png)

- [`reasoning`](https://cpoli.github.io/generativeaikit/history/reasoning_breakthroughs.html): scratchpads and chain of thought, self-consistency, tree search and verifiers, on synthetic arithmetic

  ![Chain-of-thought prompting on two-digit addition, self-consistency over sampled paths, and UCT finding winning moves](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_reasoning.png)

- [`tools`](https://cpoli.github.io/generativeaikit/history/tools_breakthroughs.html): sparse and dense retrieval, nearest-neighbour search, retrieval-augmented generation and simulated agents

  ![BM25 against TF-IDF retrieval, HNSW against LSH recall, and accuracy lost in the middle of a long context](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_tools.png)

- [`interpretability`](https://cpoli.github.io/generativeaikit/history/interpretability_breakthroughs.html): attribution, probes, induction heads, activation patching, superposition and sparse autoencoders

  ![An induction head's attention pattern, five features stored in two dimensions by superposition, and grokking on modular addition](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_interpretability.png)

- [`evaluation`](https://cpoli.github.io/generativeaikit/history/evaluation_breakthroughs.html): perplexity and calibration, text metrics, generative-model metrics and ratings from comparisons

  ![A reliability diagram before temperature scaling, Elo ratings over many games, and precision-recall curves for distributions](https://raw.githubusercontent.com/cpoli/generativeaikit/main/docs/source/_static/images/readme_evaluation.png)

## Related toolkits

generativeaikit belongs to a family of Python toolkits for learning and teaching,
built the same way:

- [blockchainkit](https://github.com/cpoli/blockchainkit) -- cryptography, consensus and blockchain systems
- [chemistrykit](https://github.com/cpoli/chemistrykit) -- computational chemistry
- [cybersecuritykit](https://github.com/cpoli/cybersecuritykit) -- cybersecurity
- [earthsciencekit](https://github.com/cpoli/earthsciencekit) -- Earth-system science
- [engineeringkit](https://github.com/cpoli/engineeringkit) -- computational engineering
- [financialkit](https://github.com/cpoli/financialkit) -- quantitative finance
- [mathematicskit](https://github.com/cpoli/mathematicskit) -- computational mathematics
- [physicskit](https://github.com/cpoli/physicskit) -- computational physics
- [tbkit](https://github.com/cpoli/tbkit) -- tight-binding models, band topology and quantum transport

## Citation

If you use generativeaikit in your research or teaching, please cite it; see
[CITATION.cff](CITATION.cff). Each release is archived on Zenodo with its own
DOI; version 0.1.0 is
[10.5281/zenodo.25680189](https://doi.org/10.5281/zenodo.25680189).

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. The bundled Shakespeare text is from Project Gutenberg eBook #100, in the
public domain; see `generativeaikit/datasets/data/README.md`.
