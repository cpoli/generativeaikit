# S16: `reasoning` (wave 2)

Follow `prompts/_domain.md` with `<name>` = `reasoning`.

**Allowed imports:** `neural`, `datasets` (arithmetic, `verify`).

**Notes:**
- ICL as regression (Garg; von Oswald): train a small Transformer on linear-regression prompts and compare it with least squares and one step of gradient descent.
- Chain of thought, scratchpads, least-to-most and STaR: multi-digit arithmetic with and without the scratchpad format. Self-consistency and verifiers use `datasets.verify` and a small trained verifier.
- Tree of thoughts and UCT/MCTS: search over arithmetic or the toy game. Process reward models: step-level labels from the scratchpad format.
- Coconut and budget forcing: on arithmetic. Unfaithful CoT: a planted bias feature that changes answers without appearing in the rationale.
