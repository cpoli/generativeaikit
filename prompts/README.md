# Session prompts

Each session starts in a fresh Claude Code session with the working directory set to
`/Users/cpoli/Code/generativeaikit`. Paste one line per session:

```
Run prompts/<file>.md
```

That file says what to read. Sessions don't paste the plan or each other's code into
their context, so each one starts small and stays focused.

| Wave | Sessions (run in parallel within a wave) | Needs |
|:--|:--|:--|
| 0 | `S00-scaffold` | nothing |
| 1 | `S01a-engine-core`, then `S01b-engine-layers` (in sequence) · `SD-datasets` · `S02-ngrams` · `S03-tokens` · `S19-evaluation` | S00 |
| 2 | `S01c-neural-docs` · `S04-attention` · `S05-recurrent` · `S06-autoencoders` · `S07-adversarial` · `S08-flows` · `S09-diffusion` · `S11-pretraining` · `S12-scaling` · `S13-alignment` · `S14-decoding` · `S15-efficiency` · `S16-reasoning` · `S17-tools` · `S18-interpretability` | S01b, SD |
| 3 | `S10-multimodal` | S03, S06, S07, S09 |
| 4 | `S20-integration` | everything |
| 5 | `S21-release` | S20, plus Phase 0 (git, GitHub, PyPI, Zenodo; your step) |
| 6 | `S22-framework-bridge` | S20; does not block S21 |

Every domain prompt is a short brief that points to `_domain.md`, which holds the
rules all domain sessions share. Edit `_domain.md` once to change every domain session.

If a session runs out of context, start a new one with
`Run prompts/<file>.md; resume: read PLAN.md "Progress notes" and continue`.
Each session adds a progress note before it finishes, so a resumed session can pick
up where the last one stopped.
