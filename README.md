# generativeaikit

| | |
|:--|:-:|
| Quality | [![License](https://img.shields.io/github/license/cpoli/generativeaikit)](https://github.com/cpoli/generativeaikit/blob/main/LICENSE) [![CI](https://github.com/cpoli/generativeaikit/actions/workflows/ci.yml/badge.svg)](https://github.com/cpoli/generativeaikit/actions/workflows/ci.yml) [![Coverage](https://badgen.net/badge/coverage/100%25/green)](#development) |
| Documentation | [![Docs](https://badgen.net/badge/docs/cpoli.github.io%2Fgenerativeaikit/blue)](https://cpoli.github.io/generativeaikit/) |
| Code style | [![Ruff](https://badgen.net/badge/code%20style/ruff/purple)](https://github.com/astral-sh/ruff) |

**Language models and generative AI, built from scratch in NumPy.**
generativeaikit is a Python toolkit for learning and teaching how language models and
generative models work, from n-grams and tokenizers to attention, diffusion,
scaling laws, alignment, reasoning and interpretability. Each idea is followed
from its history and mathematics to a small, typed implementation on generativeaikit's
own autodiff engine, a figure, and an experiment you can change.

> **Work in progress.** The nineteen subpackages are empty skeletons until
> their sessions land; see [ROADMAP.md](ROADMAP.md).

> **Everything runs offline.** No API calls, no downloaded weights, no network
> access. Tiny models reproduce mechanisms and qualitative curves, not fluent
> output. Every boundary is stated on the
> [scope page](https://cpoli.github.io/generativeaikit/scope.html).

## Install

```bash
pip install generativeaikit            # NumPy only
pip install "generativeaikit[plot]"    # adds Matplotlib for the visualizers
```

```python
import generativeaikit

text = generativeaikit.datasets.shakespeare("train")
```

## Subpackages

| Category | Subpackages |
|:--|:--|
| Foundations | `neural`, `ngrams`, `tokens` |
| Architectures | `attention`, `recurrent` |
| Generative models | `autoencoders`, `adversarial`, `flows`, `diffusion`, `multimodal` |
| Training | `pretraining`, `scaling`, `alignment` |
| Inference and use | `decoding`, `efficiency`, `reasoning`, `tools` |
| Understanding | `interpretability`, `evaluation` |

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. The bundled Shakespeare text is from Project Gutenberg eBook #100, in the
public domain; see `generativeaikit/datasets/data/README.md`.
