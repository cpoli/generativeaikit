# S19: `evaluation` (wave 1)

Follow `prompts/_domain.md` with `<name>` = `evaluation`.

**Allowed imports:** `datasets.shakespeare` only. No engine; write any learned bits with hand-written NumPy gradients.

**Notes:**
- FID, IS, precision/recall and MAUVE run on feature vectors you generate (Gaussian mixtures in R^d) with a fixed random-projection 'feature extractor'. Say clearly that this stands in for Inception features.
- pass@k: the unbiased estimator, checked against brute-force enumeration.
- Elo and Bradley–Terry (Arena): fit on simulated pairwise votes from known skills and recover the skills. LLM-as-judge position bias is simulated as a biased judge model.
- Contamination with min-k%: use n-gram model token probabilities on seen and unseen Shakespeare passages.
- Calibration: reliability diagrams and temperature scaling on synthetic logits.
