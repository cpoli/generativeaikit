# S00: scaffold (Phase 1)

Create the generativeaikit repository skeleton at `/Users/cpoli/Code/generativeaikit`. `PLAN.md` is already
there. Read its Goal, Decisions and Parallel work plan sections
(`sed -n '1,/^## Candidate breakthroughs/p' PLAN.md`), and the prompt index
`prompts/README.md`. Do not read the candidate lists.

The template is `../cybersecuritykit`. Copy and adapt its files rather than writing new
ones from scratch: `pyproject.toml`, `.pre-commit-config.yaml`, `.github/workflows/*.yml`,
`docs/Makefile`, `docs/source/conf.py`, `docs/source/index.rst`, `scope.rst`,
`MANIFEST.in`, `conftest.py`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`,
`LICENSE`, `CHANGELOG.md` and `CITATION.cff` (version 0.1.0.dev0, no DOI yet). Read
each template file once, just before you adapt it.

## Deliverables

1. **Packaging.** Use `pyproject.toml` with runtime dependencies `numpy>=1.26` (and
   matplotlib under the `plot` extra, as the template does). The `dev` extra
   includes pytest, pytest-cov, hypothesis, mypy, ruff, sphinx, sphinx-gallery,
   numpydoc or napoleon (whichever the template uses), sphinx-design and
   pre-commit. Set coverage `fail_under = 100` with branch coverage. Enable
   strict mypy. Set ruff line length to 100. Put all 19 subpackages and
   `generativeaikit/tests` in `testpaths`.
2. **Package.** Create `generativeaikit/__init__.py` with `__version__ = "0.1.0.dev0"` and
   all 19 subpackages imported, in D9's order. Add:
   - `_validation.py`: the template's validators, minus `byte_string`, plus
     `array()`, which checks ndim, shape, dtype kind and finiteness.
   - `constants.py`: `DEFAULT_SEED` and `DEFAULT_DTYPE = numpy.float64`.
   - `generativeaikit/_checkpoints/__init__.py`: `load(name) -> dict[str, np.ndarray]`,
     which reads `<name>.npz` from the package directory and raises a clear error
     naming the regeneration script, plus `save(...)`, which is used only by the
     scripts.
   - `generativeaikit/tests/test_package.py`: checks that each subpackage re-exports
     `__all__`, that `import generativeaikit` pulls in no matplotlib, and that every
     subpackage is listed in every shared registry.
3. **Nineteen skeletons**, one per domain in D9: `core/base.py`, `systems/`,
   `utils/`, `visualizers/plots.py`, `tests/`. Use the template's empty-skeleton
   form, so the package imports cleanly and coverage is 100% before any domain
   work begins.
4. **`generativeaikit/datasets/`** (shared, owned by session SD from here on).
   - Write `datasets/shakespeare.py` with `shakespeare(split="train"|"val") -> str`,
     backed by `datasets/data/shakespeare.txt`. Build that file now from Project
     Gutenberg's public-domain *Complete Works* (ebook #100): download it once with
     curl, strip the Gutenberg header and licence, and keep a contiguous selection
     of plays totalling about 1 MB. Record the source URL and the cut points in
     `datasets/data/README.md`. The fetch happens only during this build; the
     package never downloads at runtime.
   - Leave stubs for the synthetic generators, with a docstring listing what SD
     will add.
5. **Docs skeleton.**
   - `conf.py` has the `SUBPACKAGES` table (19 rows: name, category, one-line
     summary, an empty hero) and generates the grids.
   - The gallery switch reads `GENERATIVEAIKIT_GALLERY=<name>` and runs only that
     domain's examples, mirroring the template's `CYBERSECURITYKIT_GALLERY`.
   - Stub pages `api/<name>.rst`, `history/<name>_breakthroughs.rst`,
     `exercises/<name>.rst` and `examples/<name>/README.rst` for all 19 domains,
     with every index toctree already listing them.
   - `scope.rst` states D2, D3 and D6: the models are tiny and reproduce
     mechanisms and qualitative curves, not fluent output.
6. **`scripts/make_checkpoints.py`** discovers and runs
   `scripts/checkpoints/<name>.py` (none exist yet) and records the seed and
   version in each `.npz`.
7. **CI workflows** adapted from the template. Python 3.10–3.15 on Linux and macOS.
   The docs job sets a sphinx-gallery cache.
8. **`CLAUDE.md`**, adapted from `../cybersecuritykit/CLAUDE.md`. Keep it under
   about 120 lines; every session reads it in full.
   - Scope rule: D3. Boundaries: D8. Commands with `GENERATIVEAIKIT_GALLERY`.
   - Architecture: NumPy is allowed in core, matplotlib only in `visualizers/`.
     Seeds use `np.random.default_rng(seed)`, never the global state.
   - The shared-file and parallel-session rules, and the runtime budget (D6).
   - Conventions: the template's, plus "float64 unless a breakthrough is about
     precision" and "results are frozen dataclasses holding arrays; never mutate
     them".
   - Three sections for later sessions to fill:
     - "Engine API (frozen)": placeholder for S01b.
     - "Datasets API": placeholder for SD; list `shakespeare` now.
     - "Cross-domain imports": empty list.
9. A `README.md` stub and `ROADMAP.md`, which lists the sessions from
   `prompts/README.md` as unchecked items.

## Done means

```bash
python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy
pytest -q --cov=generativeaikit --cov-branch    # 100%
cd docs && MPLBACKEND=Agg make html    # no warnings, all stubs render
python -m build && twine check dist/*
```

Do not run git. Mark Phase 1 done in `PLAN.md`, add a progress note, and reply in at
most 5 lines.
