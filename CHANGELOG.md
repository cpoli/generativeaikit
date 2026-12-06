# Changelog

## [Unreleased]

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
