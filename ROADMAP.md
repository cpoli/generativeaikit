# generativeaikit roadmap

What isn't done yet, as the session checklist from `prompts/README.md`.
`PLAN.md` holds the decisions, the parallel work plan and the candidate
breakthroughs. Tick a box when its session finishes.

## Conventions

- One session per item, run as `Run prompts/<file>.md`. A domain session owns
  only its own directories (`CLAUDE.md`, "Parallel sessions").
- Every item ends with ruff, mypy, pytest at 100% coverage, and a clean
  `make html` passing.
- Offline and NumPy only, except the S22 bridge pages (PLAN.md D2, D3).

## Wave 0

- [x] S00-scaffold

## Wave 1 (needs S00)

- [x] S01a-engine-core, then S01b-engine-layers
- [x] SD-datasets
- [x] S02-ngrams
- [x] S03-tokens
- [x] S19-evaluation

## Wave 2 (needs S01b and SD)

- [x] S01c-neural-docs
- [x] S04-attention
- [x] S05-recurrent
- [x] S06-autoencoders
- [x] S07-adversarial
- [x] S08-flows
- [x] S09-diffusion
- [x] S11-pretraining
- [x] S12-scaling
- [x] S13-alignment
- [x] S14-decoding
- [x] S15-efficiency
- [x] S16-reasoning
- [x] S17-tools
- [x] S18-interpretability

## Wave 3 (needs S03, S06, S07, S09)

- [x] S10-multimodal

## Wave 4 (needs everything)

- [ ] S20-integration

## Wave 5 (needs S20 and Phase 0: git, GitHub, PyPI, Zenodo)

- [ ] S21-release

## Wave 6 (needs S20; does not block S21)

- [ ] S22-framework-bridge: a "From NumPy to PyTorch and JAX" docs section, the
  kit's version beside its framework equivalent. Prompt not written yet.
  - Pages: autodiff (PyTorch and JAX), training loop and Adam (PyTorch and JAX),
    causal self-attention (PyTorch), a tiny GPT block (PyTorch), a diffusion
    training step (PyTorch), per-example gradients with `vmap` (JAX).
  - Static pages outside the executed gallery; no change to the package, its
    dependencies or its extras.
  - The snippets run in a separate, non-blocking CI job.
