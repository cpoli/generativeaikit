# S12: `scaling` (wave 2)

Follow `prompts/_domain.md` with `<name>` = `scaling`.

**Allowed imports:** `neural`, `datasets`.

**Notes:**
- Sweeps are the slow part. Run each sweep once in `scripts/checkpoints/scaling.py`, store only the loss tables (not weights) in the `.npz`, and let the examples fit and plot from them. Unit tests run 3-point mini-sweeps.
- Fitting: power laws with irreducible loss, plus Chinchilla's approach 3 (parametric fit) with bootstrap confidence intervals.
- Grokking: `datasets.modular_addition` with weight decay. Store the curve in a checkpoint; the mechanism belongs to `interpretability`.
- Emergence against the metric artifact: the same models scored with exact match and with token-level log-likelihood.
- Test-time compute: best-of-N and majority vote against model size on arithmetic, using `datasets.verify`.
