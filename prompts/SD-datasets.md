# SD: shared synthetic datasets

You own `generativeaikit/datasets/`. Read `CLAUDE.md`, then `grep -E '^\| D(3|5|6) ' PLAN.md`
and the existing `generativeaikit/datasets/` stubs. NumPy only; do not import the engine.

Write each generator test first. Each one is a pure function of `(..., seed)` that
returns a frozen dataclass of arrays plus the vocabulary or metadata:

- **Text**: a `CharTokenizer` for character vocabularies, plus `batches(ids,
  context, batch, seed)`, an infinite seeded iterator.
- **Formal languages**: Dyck-k, a toy PCFG with a sampler and the exact
  per-sentence log-probability, and copy, reverse and sort tasks.
- **Arithmetic**: `modular_addition(p)` with all pairs and a train/val split
  fraction (for grokking); multi-digit addition and multiplication strings with
  an optional scratchpad format; and `verify(answer, problem)`, which is the
  reward oracle for `alignment` and `reasoning`.
- **Associative recall**: key-value lists followed by a query, plus the
  induction-head pattern `[A][B] … [A] → [B]`.
- **A toy board game**: 6×6 Othello-like legal-move sequences, with the board
  state for every prefix. `interpretability` probes these.
- **2D distributions**: moons, spirals, rings, a Gaussian mixture, a
  checkerboard. Each has an exact log-density where one exists.
- **Images**: 8×8 and 16×16 shapes (circle, square, triangle, bar; position,
  size and colour are attributes) and a 7-segment-style digit font, with labels;
  plus `caption(attributes)`, a deterministic caption grammar.
- **Audio**: `tones(freqs, sr, seconds)` and chords.

All generators must be fast: under 50 ms for typical sizes. No faces, no real people.

Finally, fill in the "Datasets API" section of `CLAUDE.md` (at most 25 lines; one line
per name, with its signature). Run the coverage, mypy and ruff checks from
`_domain.md` on `generativeaikit/datasets`. Add a progress note. Reply in at most 5 lines.
