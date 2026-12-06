# S13: `alignment` (wave 2)

Follow `prompts/_domain.md` with `<name>` = `alignment`.

**Allowed imports:** `neural`, `datasets` (arithmetic, grammars, `verify`).

**Notes:**
- Use a fixed pipeline. A base `TinyGPT` (a checkpoint) gets SFT, then a reward model or preferences, then the policy update. The simulated 'human' preference is a known hidden reward, so the examples can measure overoptimization (Gao et al.) exactly.
- PPO with a KL penalty, DPO, IPO, KTO and GRPO all share one rollout and logprob utility. Each test checks its loss against a hand computation on a 2-token toy.
- RLVR and R1-Zero-style: reward from `datasets.verify` on multi-digit addition; show the response length growing.
- Sycophancy: a preference model that rewards agreeing with a stated belief. Constitutional AI and RLAIF: the critic is a rule-based scorer.
- The 2026 self-distilled RLVR entry is [check]: confirm it or swap it.
