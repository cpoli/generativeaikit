# Shared instructions for domain sessions

You are building one domain subpackage of generativeaikit. The brief that sent you here names
the domain `<name>`, its session id, and anything specific to it.

## Read only this

1. `CLAUDE.md`, all of it. It covers the conventions, the frozen engine API, the
   datasets API, the commands and the import rules.
2. Your own breakthroughs:
   `sed -n '/^### <name>$/,/^### /p' PLAN.md`. Also read D2, D3, D6, D7 and D11:
   `grep -E '^\| D(2|3|6|7|11) ' PLAN.md`.
3. Your stub pages and any files already in your own directories.
4. For the imports your brief allows, read only the `__init__.py` exports and the
   docstrings of the names you use. Do not browse other domains' code, tests or
   examples.

When you need the house style for a history entry, an example, or a test, read **one**
file from `../cybersecuritykit` (for example
`docs/source/history/symmetric_breakthroughs.rst`, one `plot_*.py`, one test module),
not whole directories.

## Build order

Work one breakthrough family at a time, test first:

1. Choose at least 15 entries from your candidate list. Swap any candidate that cannot
   be done faithfully within D6, and say why in the progress note.
2. For each `systems/` module: write the tests, then the code, then run
   `pytest generativeaikit/<name>/tests -q`. Each test needs an independent check: a closed
   form, a finite-difference gradient (`neural.gradcheck`), a published toy result,
   an invariant (for example: probabilities sum to 1, a sampler matches its target
   distribution, the KV cache output equals the full recompute, an inverse round-trips),
   or a failure case. Keep each test under 1 s and each config at or below 25k
   parameters.
3. Add the result dataclasses in `core/base.py`, the helpers in `utils/`, and the
   plots in `visualizers/plots.py` as they are needed. Keep the plots tested too.
4. Write one gallery example per breakthrough at
   `examples/<name>/<topic>/plot_NN_<slug>.py`. Each one must have fixed seeds and
   assertions, run in under 30 s, and stay at or below about 100k parameters and
   2k steps. Time every example with `time python <file>`. If one cannot fit the
   budget, write `scripts/checkpoints/<name>.py` to produce
   `generativeaikit/_checkpoints/<name>_<slug>.npz` (at most 1 MB each), and have the example
   load it with `generativeaikit._checkpoints.load`.
5. Write the history page, then the API page, then the exercise page (at least 6
   exercises with solutions in dropdowns).
6. Verify the [check] entries: one targeted web search each, against the primary
   source. Fix the date or venue and remove the mark. Do not add sources you have
   not checked.

## Done means

All of these pass:

```bash
ruff check generativeaikit/<name> examples/<name> && ruff format --check generativeaikit/<name> examples/<name>
mypy generativeaikit/<name>
pytest generativeaikit/<name> -q --cov=generativeaikit/<name> --cov-branch --cov-report=term-missing   # 100%
pytest --doctest-modules generativeaikit/<name> --ignore-glob="*/tests/*"
cd docs && GENERATIVEAIKIT_GALLERY=<name> MPLBACKEND=Agg make html   # your gallery only, no warnings
```

Run the docs build once at the end, plus once more after you fix any warnings. Do not
run the full test suite or the full docs build; other sessions are working in
parallel. Follow the TDD loop for code only, not for docs.

## Boundaries

- Edit only `generativeaikit/<name>/`, `examples/<name>/`, `scripts/checkpoints/<name>.py`,
  `generativeaikit/_checkpoints/<name>_*.npz`, and your three pages under `docs/source/`.
- If you must change a shared file (`docs/source/conf.py` aliases, `constants.py`,
  `_validation.py`), re-read it immediately before the edit and keep the edit to a few
  lines.
- Do not change `neural` or `datasets`. If you need an engine or dataset change, work
  around it locally and request it in your progress note.
- If you import from another domain, add one bullet under "Cross-domain imports" in
  `CLAUDE.md` (re-read it first).
- No git commands. No network access at runtime. Follow the scope rule in `CLAUDE.md`.

## Finish

Append one dated bullet to "Progress notes" in `PLAN.md` (re-read it first). Include:
which breakthroughs you shipped and which you swapped, any engine or dataset requests,
any checkpoints you added, and the slowest example's time. Then reply in at most
5 lines.
