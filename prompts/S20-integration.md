# S20: integration (Phase 3)

All domain sessions are done. Read `CLAUDE.md`, then the Phases and Progress notes
sections of `PLAN.md`. Read code only where a note or a failure points you.

1. **Engine and dataset requests** from the progress notes. Apply each one
   only if it stays backward compatible. Update the API sections of
   `CLAUDE.md`, and re-run the affected domains' tests (named in the notes).
2. **Full checks.** Run these once, then fix what they find:
   `ruff check .`, `mypy`, `pytest -q --cov=generativeaikit --cov-branch`, the doctests,
   and the full `make html` and `make doctest`. Run them only once and then fix,
   not in a loop.
3. **Docs cleanup.** Deduplicate `napoleon_type_aliases` and
   `nitpick_ignore`, and remove stale entries. Run `scripts/make_checkpoints.py`;
   check the 5 MB total and that each example's timing is under 30 s, using
   `sg_execution_times.rst`. Report the 10 slowest examples.
4. **Write**:
   - `README.md`, with a bullet per subpackage and a hero image per
     subpackage (the hero column in `SUBPACKAGES`);
   - `glossary.rst`, `start_here.rst`, `quickstart.rst` and
     `notebooks/quickstart.ipynb`;
   - three cross-subpackage tutorials:
     - "one TinyGPT end to end": tokens, pretraining, alignment, decoding,
       evaluation;
     - "inside a trained model": interpretability on the pretraining
       checkpoint;
     - "from noise to images": autoencoders, diffusion, multimodal;
   - a simple SVG logo.
5. **Consistency pass** across the history pages: every page has at least 15
   entries, each with its own example; no example is shared between
   breakthroughs; no [check] marks remain; each page has an epigraph.

Mark Phase 3 done and add a progress note to `PLAN.md`. Reply in at most 8 lines.
Do not run git.
