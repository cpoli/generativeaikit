# S01b: engine layers, training and `TinyGPT` (`neural`, part 2 of 3)

You need S01a to be finished. Read `CLAUDE.md`, then
`grep -E '^\| D(4|6) ' PLAN.md`, the S01a progress note, and `generativeaikit/neural/__init__.py`
plus the docstrings of `Tensor` and `gradcheck`. Do not re-read S01a's tests.

## Build (test first, gradcheck everything that has parameters)

- **`Module`**: `parameters()`, `named_parameters()`, `state_dict()`,
  `load_state_dict()`, and `train()`/`eval()` modes.
- **Layers**: `Linear`, `Embedding`, `LayerNorm`, `RMSNorm`, `Conv1d`, `Conv2d`
  (im2col), `ConvTranspose2d` or `Upsample` plus conv, `LSTMCell`, `GRUCell`,
  `MLP`.
- **`CausalSelfAttention`** (multi-head, optional mask, `kv_cache`) and a
  pre-LN `TransformerBlock`. Positions are learned or sinusoidal only;
  `attention` teaches the rest.
- **Initializers**: normal, Xavier/Glorot and He.
- **Optimizers**: `SGD` (with momentum), `Adam`, `AdamW`. Also gradient
  clipping by global norm.
- **Schedules**: constant, linear warmup, cosine, as plain functions of the step.
- **`train(model, batches, loss_fn, optimizer, steps, seed, log_every) -> TrainResult`**,
  where `TrainResult` is a frozen dataclass holding the loss curve and timing.
- **`TinyGPT(vocab, d_model, n_layers, n_heads, context, seed)`** with
  `generate(prompt, steps, temperature, rng)`. The KV cache must match a full
  recompute exactly; that is a test. Add one config constant per size used in
  the Baseline (`TINY_25K`, `SMALL_100K`).
- **Speed test**: a seeded `SMALL_100K` step on Shakespeare characters must stay
  within the D6 budget. Assert this in `scripts/bench_engine.py`, not in pytest.

## Freeze the API

Write the "Engine API (frozen)" section of `CLAUDE.md`, in at most 40 lines. List each
public name with a one-line signature and its purpose, plus the D4 rule: wave-2
sessions request changes and never make them. This section is the only engine
documentation wave-2 sessions read, so it must be enough to use the engine without
opening the source.

## Done means

100% coverage, plus ruff, mypy and doctests on `generativeaikit/neural` (see `_domain.md`). Add a
progress note. Reply in at most 5 lines.
