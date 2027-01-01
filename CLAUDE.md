# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An educational, typed Python toolkit for language models and generative AI: nineteen domain subpackages in six categories (PLAN.md D9), each following an idea from its history and mathematics to a small API, a gallery experiment and an exercise page. Every model is written from scratch in NumPy and trained on `generativeaikit.neural`, the package's own autodiff engine. It is deliberately *not* a production ML library: tiny models reproduce mechanisms and qualitative curves, not fluent output.

generativeaikit is a sibling of `../mathematicskit`, `../cybersecuritykit` and the other kits and follows their architecture. When a convention seems underspecified, check how cybersecuritykit handles it rather than inventing one. `PLAN.md` holds the decisions, the parallel work plan and the candidate breakthroughs; `ROADMAP.md` holds the session checklist.

## Scope rule D3 (non-negotiable)

Offline and simulated only. No model API calls, no downloaded weights or data, no network access, at build time or run time. Tools that agents call are simulated in-process (calculator, key-value store, toy database, gridworld); model output is never executed. Synthetic images contain no faces or personal data. Text data is the bundled public-domain Shakespeare corpus or a seeded synthetic generator in `generativeaikit.datasets`. A breakthrough that cannot be taught under this rule is replaced, not approximated. See `SECURITY.md`.

**D2:** NumPy only, from scratch. No torch, jax or sklearn, not even as test oracles; check gradients against finite differences with `neural.gradcheck`. Only exception: the static framework bridge pages in the docs (S22).

**Boundaries D8:** mathematicskit keeps optimization, probability, statistics, information theory and linear algebra; cybersecuritykit's `privacy` keeps DP, DP-SGD and membership inference; physicskit keeps Langevin dynamics and statistical mechanics; financialkit keeps time series. Cross-link those topics instead of re-teaching them. There is no import dependency between the kits.

## Commands

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install

ruff check . && ruff format --check .        # line length 100
mypy                                         # strict, blocking in CI
pytest -q -n auto --dist worksteal --cov=generativeaikit --cov-branch  # must stay at 100% statements and branches
# only the tests affected by your changes since the record was written (what CI runs on a
# push; add the same two options to the doctest command, with another record)
MPLBACKEND=Agg python -m pytest -p docs.affected_tests --affected=.affected/unit.json -q -n auto --dist worksteal
pytest generativeaikit/ngrams/tests
pytest -n auto --dist worksteal --doctest-modules generativeaikit --ignore-glob="*/tests/*"

# docs: warnings are errors (nitpicky = True). Run only one domain's examples;
# the others render unexecuted. GENERATIVEAIKIT_GALLERY_JOBS=1 runs them serially.
cd docs && GENERATIVEAIKIT_GALLERY=ngrams MPLBACKEND=Agg make html

python scripts/make_checkpoints.py <domain>  # regenerate generativeaikit/_checkpoints/<domain>_*.npz
python -m build && twine check dist/*
```

CI: `ci.yml` runs lint, tests on Python 3.10 and 3.15, mypy, the build and a wheel smoke test outside the source tree; `docs.yml` builds the HTML from the last passing build's cache; `release.yml` runs on a `vX.Y.Z` tag matching `__version__`, CITATION.cff and a CHANGELOG section. A push or PR runs only the affected tests (`docs/affected_tests.py`), on Linux; the full suite, with coverage and on macOS too, runs nightly and before a release.

## Architecture

**One subpackage per domain** at `generativeaikit/<name>/`: `core/base.py` (frozen result dataclasses, never bare tuples), `systems/` (one module per breakthrough family), `utils/` (helpers), `visualizers/plots.py` (matplotlib; functions take `ax=None` and return the `Axes`), `tests/`. Each `__init__.py` re-exports the `__all__` of `core`, `core.base` and `systems`, and never imports `visualizers`.

**NumPy is a core import; matplotlib appears only in `visualizers/`.** `import generativeaikit` must not load matplotlib; `generativeaikit/tests/test_package.py` checks that, the re-exports and every shared registry below.

Shared across all subpackages:
- `_validation.py`: `integer()`, `seed()`, `probability()`, `positive()`, `array()` (ndarray with optional `ndim`, `shape` with `None` wildcards, dtype `kind`, finiteness).
- `constants.py`: `DEFAULT_SEED`, `DEFAULT_DTYPE` (`np.float64`). Shared constants live here, never inlined.
- `_checkpoints/`: `load(name)` and `save(name, arrays, seed=, version=)` for `<domain>_<slug>.npz` files, `allow_pickle=False`. Produced by `scripts/checkpoints/<domain>.py` defining `build(seed)`; see `scripts/checkpoints/README.md`.
- `datasets/`: shared corpora and generators (see "Datasets API").

**Already registered for every domain** (do not re-add): the import and `__all__` entry in `generativeaikit/__init__.py`, `testpaths` in `pyproject.toml`, the `SUBPACKAGES` row in `docs/source/conf.py` (generates every grid; a session may fill its own `summary` and `hero`), the api/history/examples/exercises/subpackages index toctrees, and the stub pages `docs/source/api/<name>.rst`, `history/<name>_breakthroughs.rst`, `exercises/<name>.rst`, `examples/<name>/README.rst`.

**Determinism:** randomness comes from `np.random.default_rng(seed)` with an explicit seed argument, never `np.random.seed` or global state.

## Parallel sessions

Domains are built one per session in waves (PLAN.md "Parallel work plan"; `prompts/`). A session edits only its own `generativeaikit/<name>/`, `examples/<name>/`, its own doc pages, its own `scripts/checkpoints/<name>.py` and checkpoints. Before editing any shared file (`conf.py` aliases or its own row, `constants.py`, `_validation.py`, `CHANGELOG.md`, `ROADMAP.md`, `PLAN.md` progress notes, this file's cross-domain list), re-read it immediately before the edit and keep the change minimal. `neural` is frozen after S01b (D4): wave-2 sessions write engine requests as PLAN.md progress notes, and S20 applies them.

## Runtime budget D6

Unit tests: at most 25k parameters, under 1 s each. Gallery examples: at most about 100k parameters and 2k steps, under 30 s on an M4; anything larger loads a checkpoint. Checkpoints (D7): each at most 1 MB, at most 5 MB in total, seed and version recorded. Docs builds rerun an example only if it, or package code it ran, changed (`docs/gallery_cache.py`); delete `docs/source/api/gallery` to rerun all.

## Conventions

- Coverage is 100% (enforced); add real boundary and failure tests, never exclusions. Use `hypothesis` for properties; compare against closed forms, finite differences or fixed-seed behaviour. Compare floats with `np.allclose` or `abs(a - b) < 1e-10`.
- float64 unless a breakthrough is about precision (quantization, mixed precision).
- Results are frozen dataclasses holding arrays; never mutate them (copy, then build a new result).
- Math single-letter names (`n`, `k`, `x`, `W`) are intentional; see the ruff ignores.
- Public functions need type annotations and NumPy-style docstrings citing their source. Sphinx is `nitpicky`, so new types in docstrings may need `napoleon_type_aliases` entries in `conf.py`.
- History: one page per subpackage, entries as `YEAR -- Title`, prose with a `.. math::` block, an *Implementation:* line stating how the tiny version differs, a *References:* line with a primary source, and `.. minigallery::` linking its own example(s). Each page opens with an epigraph. A product launch is not a breakthrough; 2024+ entries carry a [check] mark (D11).
- Exercise pages use `.. doctest::`, with solutions in `.. dropdown::` boxes.
- Examples: `examples/<name>/plot_NN_<slug>.py` (topic subfolders with a `README.rst` allowed); `r"""` docstring title, one `# %%` cell with every import, fixed seeds and assertions, `plt.show()` at the end, a final `# Exercise` cell. `docs/source/api/gallery/` is generated; never edit it.
- Releases cite the release's own Zenodo version DOI, never the concept DOI.

## Engine API (frozen)

Frozen after S01b (D4); S20 applied the requests queued by the domain sessions, all backward compatible. Request further changes as a PLAN.md progress note. float64 by default; `rng` accepts a seed or a `Generator` (`as_rng(rng)` normalizes it). No double backward: gradients are hand-derived arrays, not tape nodes.

- `Tensor(data, requires_grad=False, dtype=None)`: `.data`, `.grad`, `.backward(grad=None)` (iterative tape), `.item()`, `.shape`, `.ndim`, operators `+ - * / @ ** []`, `.sum/.mean/.reshape/.transpose`
- `no_grad()` context manager, `is_grad_enabled()`
- `gradcheck(fn, inputs, eps=1e-6, atol=1e-5, rtol=1e-4, seed) -> GradcheckResult(passed, max_abs_error, max_rel_error, analytic, numeric)`: central differences in float64
- Elementwise: `add sub mul div pow neg exp log tanh sigmoid relu leaky_relu(x, slope=0.2) gelu silu softplus abs where(cond, a, b) masked_fill(x, mask, value) astype`
- Reductions and shape: `sum mean max logsumexp(x, axis, keepdims)`, `reshape transpose getitem concat stack`, `matmul`
- `softmax/log_softmax(x, axis=-1)`, `cross_entropy(logits, targets, ignore_index=None)` (mean over unignored), `dropout(x, p, rng)`
- Fused: `linear(x, W, b)`, `layer_norm(x, gain, bias, eps)`, `rms_norm(x, gain, eps)`, `scaled_dot_product_attention(q, k, v, mask)` (mask `True` = hidden), `upsample(x, scale)` (nearest), `avg_pool(x, size=2)` over the spatial axes
- `Module`: `forward`, `__call__`, `parameters()`, `named_parameters()`, `num_parameters()`, `zero_grad()`, `train()`/`eval()` (`.training`), `state_dict()`, `load_state_dict(d)`
- Layers: `Linear(in, out, bias, rng, init)`, `Embedding(n, dim, rng, std)`, `LayerNorm(dim)`, `RMSNorm(dim)`, `Dropout(p, rng)`, `MLP(sizes, activation, rng)`
- `Conv1d/Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias, rng)` (im2col), `ConvTranspose2d(in_ch, out_ch, kernel_size, stride, padding, bias, rng)`, `Upsample(scale)`, `BatchNorm(channels, momentum=0.1, eps=1e-5)` (running statistics are not in `state_dict`)
- `LSTMCell(in, hidden, rng)(x, state=None) -> (h, c)`; `GRUCell(in, hidden, rng)(x, h=None) -> h`
- `CausalSelfAttention(d_model, n_heads, rng, bias, causal=True)(x, mask=None, kv_cache=None)`; `KVCache()` (`.k`, `.v`, `.length`)
- `TransformerBlock(d_model, n_heads, rng, mlp_ratio=4, dropout=0.0, causal=True)`: pre-LN, `causal=False` for an encoder block; `sinusoidal_positions(n, dim)`
- Init: `fans(shape)`, `init_normal(shape, rng, std=0.02)`, `xavier_uniform/xavier_normal(shape, rng, gain)`, `he_normal/he_uniform(shape, rng)`
- Optimizers: `SGD(params, lr, momentum, weight_decay)`, `Adam(params, lr, betas, eps, weight_decay)` (L2), `AdamW` (decoupled, 0.01); `.step()`, `.zero_grad()`, `.lr`
- `clip_grad_norm(params, max_norm) -> float` (norm before clipping)
- Schedules (pure functions of step): `constant(step, lr)`, `linear_warmup(step, lr, warmup)`, `cosine(step, lr, total, warmup=0, min_lr=0)`
- `train(model, batches, loss_fn, optimizer, steps, seed, log_every=100, schedule=None, clip=None) -> TrainResult(losses, lrs, grad_norms, log_steps, log_losses, seconds)`: `batches` is `rng -> batch` or an iterable; `loss_fn(model, batch) -> Tensor`; `.seconds_per_step`
- `GPTConfig(vocab, d_model, n_layers, n_heads, context)`; `TINY_25K` (25,472 non-embedding parameters), `SMALL_100K` (100,096); vocab 84 is the Shakespeare `CharTokenizer`
- `TinyGPT(vocab, d_model, n_layers, n_heads, context, seed, positions="learned"|"sinusoidal", tie_weights=True)`: `.from_config(cfg, seed)`, `(ids, kv_cache=None) -> logits`, `.loss(ids, targets)`, `.new_cache()`, `.non_embedding_parameters()`
- `TinyGPT.generate(prompt, steps, temperature=1.0, rng=None, use_cache=True) -> ids`: a `(T,)` prompt or a `(B, T)` batch of equal-length prompts; the cached path equals a full recompute (tested); `sample_logits(logits, temperature, rng)` (0 = argmax)
- Speed: `scripts/bench_engine.py` asserts the D6 budget of 15 ms per `SMALL_100K` training step

## Datasets API

NumPy only; each generator is a pure function of `(..., seed)` returning a frozen dataclass of arrays plus vocabulary or metadata, under 50 ms at typical sizes.

- `CharTokenizer(chars)`, `.from_text(text)`, `.encode(text)`, `.decode(ids)`, `.vocab_size`
- `batches(ids, context, batch, seed) -> Iterator[Batch]`: infinite; `Batch(x, y)` with `y` shifted by one
- `dyck(n, k, length, seed) -> DyckData`: uniform balanced strings over `k` bracket types, with depth
- `toy_pcfg() -> PCFG`; `PCFG(rules, start)`: `.sample(n, seed) -> PCFGSample`, `.log_prob(sentence)` (exact, inside algorithm)
- `sequence_task(kind="copy"|"reverse"|"sort", n, length, vocab_size, seed) -> SequenceTask(tokens, mask, vocab)`
- `modular_addition(p, train_fraction=0.3, seed=0) -> ModularAddition`: all `(a, b, (a + b) % p)` with a train/test split
- `arithmetic(n, digits, op="+"|"*", scratchpad=False, seed=0) -> ArithmeticProblems`; `ARITHMETIC_CHARS`
- `verify(answer, problem) -> bool`: checks the final answer of an arithmetic string
- `associative_recall(n, pairs, n_keys, n_values, seed, query_index=None) -> RecallTask`
- `induction(n, length, vocab_size, seed) -> SequenceTask`: `... A B ... A -> B`
- `othello(n, seed) -> OthelloGames(moves, lengths, boards, to_move, legal)`: 6x6, board at every prefix; `BOARD_SIZE`
- `moons`, `spirals`, `rings`, `gaussian_mixture`, `checkerboard(n, ..., seed=0) -> Points2D(x, labels, log_density)`: exact `log_density` except moons and spirals (`None`)
- `shapes(n, size=8|16, seed=0) -> ShapeImages`: coloured shapes with attributes and captions; `SHAPES`, `COLOURS`
- `caption(attributes) -> str`: `"a {size} {colour} {shape} in the {position}"`
- `digits(n, size=8|16, seed=0) -> DigitImages`: seven-segment font digits at random offsets
- `tones(freqs, sr=8000, seconds=1.0, noise=0.0, seed=DEFAULT_SEED) -> Audio`; `chords(n, sr=8000, seconds=0.5, seed=0) -> Chords`
- `datasets.shakespeare(split="train" | "val") -> str`: ~1 MB of Project Gutenberg #100 (Julius Caesar through A Midsummer Night's Dream), last ~10% at a line boundary is `val`. Source and cut points in `generativeaikit/datasets/data/README.md`.

## Cross-domain imports

One way only (wave 2 may import wave 1 and `neural`; wave 3 may import waves 1-2). Record each one here as `<importer>` imports `<names>` from `<module>`:

- `multimodal` imports `discriminator_loss`, `generator_loss` from `generativeaikit.adversarial`
- `multimodal` imports `VQVAE`, `train_vqvae` from `generativeaikit.autoencoders`
