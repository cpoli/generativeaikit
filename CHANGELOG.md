# Changelog

## [Unreleased]

### Added

- earthsciencekit in the docs home's related toolkits.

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
