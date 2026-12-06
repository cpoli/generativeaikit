# S02: `ngrams` (wave 1)

Follow `prompts/_domain.md` with `<name>` = `ngrams`.

**Allowed imports:** `datasets.shakespeare` only. No engine.

**Notes:**
- Bengio 2003: write the forward and backward passes by hand in NumPy, and gradcheck them against central differences you write yourself.
- infini-gram: build a suffix array over the corpus (Manber–Myers or the NumPy doubling method) and run unbounded-n counts on it.
- Measure every smoothing method's perplexity on `shakespeare('val')`; one comparison table plot reused across entries is fine, but each entry still gets its own example.
