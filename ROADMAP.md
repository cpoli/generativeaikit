# generativeaikit roadmap

What isn't done yet, as the session checklist from `prompts/README.md`.
`PLAN.md` holds the decisions, the parallel work plan and the candidate
breakthroughs. Tick a box when its session finishes.

## Conventions

- One session per item, run as `Run prompts/<file>.md`. A domain session owns
  only its own directories (`CLAUDE.md`, "Parallel sessions").
- Every item ends with ruff, mypy, pytest at 100% coverage, and a clean
  `make html` passing.
- Offline and NumPy only (PLAN.md D2, D3).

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
