# S14: `decoding` (wave 2)

Follow `prompts/_domain.md` with `<name>` = `decoding`.

**Allowed imports:** `neural`, `datasets`.

**Notes:**
- Every sampler is a pure function of `logits` and an `rng`. Test them on a known categorical distribution with a chi-square check, and test the Gumbel-max sampler against the softmax distribution.
- Speculative decoding: assert that the output distribution exactly matches the target model's distribution (by exact enumeration on a tiny vocabulary). Report the acceptance rate.
- Watermarking: green-list detection with a z-score, plus the false positive rate on unwatermarked text.
- Grammar-constrained decoding: an FSM or regex over the `datasets` arithmetic grammar; every output parses.
- Viterbi and beam search: run on a toy HMM and on `TinyGPT` with length penalties.
