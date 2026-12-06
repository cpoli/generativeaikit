# S01a: engine core (`neural`, part 1 of 3)

This session is on the critical path: every wave-2 session waits for S01b, which builds
on your work. Correctness and a clean API matter more than breadth.

Read `CLAUDE.md`, then `grep -E '^\| D(2|4|6|10) ' PLAN.md`, then the Baseline section
of `PLAN.md`. Do not read the candidate lists.

## Build in `generativeaikit/neural/` (test first)

- **`Tensor`**: a tape-based reverse-mode autodiff tensor wrapping an `np.ndarray`.
  It records `requires_grad`, `grad` and a parent closure list, and exposes
  `backward()` (topological order, iterative rather than recursive) and
  `no_grad()` (a context manager). The dtype defaults to float64; float32 and
  float16 are allowed.
- **Operations**, each with a vector-Jacobian product:
  - arithmetic: add, sub, mul, div, neg, pow, with broadcasting and an
    unbroadcast in the backward pass;
  - `matmul` (batched); `sum`, `mean`, `max` over axes; `reshape`,
    `transpose`, `getitem` (basic and integer-array indexing, with a scatter-add
    backward pass), `concat`, `stack`;
  - elementwise: `exp`, `log`, `tanh`, `sigmoid`, `relu`, `gelu` (tanh form),
    `silu`;
  - `softmax`, `log_softmax` and `logsumexp`, all numerically stable;
  - `where`, `masked_fill`, `dropout(p, rng)`;
  - fused `cross_entropy(logits, targets, ignore_index=None)`.
  Keep the op set small; S01b may add only conv and recurrent cells.
- **`gradcheck(fn, inputs, eps, atol, rtol) -> GradcheckResult`**: central
  differences in float64. Every op test uses it, and hypothesis drives shapes,
  including broadcasting cases.
- **Performance check.** Reproduce the Baseline's 100k-parameter step (forward
  plus backward of a 2-layer GPT built from these ops, with a temporary
  attention written inline in the test or bench). Record the ms per step against
  the hand-written 13 ms. If it is above about 40 ms, profile it and fix the
  overhead first: avoid extra copies, reuse buffers, accumulate gradients in
  place. Put the benchmark in `scripts/bench_engine.py`, not in the tests.

Keep the public names in `neural/__init__.py`. Write NumPy docstrings that cite
Linnainmaa 1970, Wengert 1964, and Griewank & Walther for the reverse-mode design.

## Done means

Coverage of `generativeaikit/neural` is 100% under the commands in `_domain.md`'s "Done means",
except the docs build: S01c writes the docs. Add a progress note with the benchmark
numbers. Reply in at most 5 lines.
