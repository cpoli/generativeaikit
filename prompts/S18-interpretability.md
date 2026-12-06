# S18: `interpretability` (wave 2)

Follow `prompts/_domain.md` with `<name>` = `interpretability`.

**Allowed imports:** `neural`, `datasets` (recall/induction, Othello-like game, modular addition).

**Notes:**
- Train the target models once in `scripts/checkpoints/interpretability.py`: an induction-head 2-layer attention-only model, an IOI-style template model, an Othello-like game model, a modular-addition grokking model, and a superposition toy model. Examples load these checkpoints.
- Activation patching and causal tracing: a generic hook utility over `neural` modules, written in this domain. Do not change `neural`; wrap its modules instead.
- Grokking progress measures: Fourier features of the embedding (Nanda et al.).
- SAEs and transcoders: trained on the cached activations. Attribution graphs [check]: a small version on the transcoder, or swap the entry.
- Saliency, LIME, SHAP, IG and TCAV: run on a small image classifier over `datasets` shapes. SHAP is checked against exact Shapley values on 4 features.
