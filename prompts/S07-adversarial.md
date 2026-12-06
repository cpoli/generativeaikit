# S07: `adversarial` (wave 2)

Follow `prompts/_domain.md` with `<name>` = `adversarial`.

**Allowed imports:** `neural`, `datasets` (2D, images).

**Notes:**
- Show most GAN dynamics on 2D mixtures (mode collapse, unrolling, WGAN-GP, R1, spectral norm, TTUR), where each one trains in seconds; use 8×8/16×16 images only for DCGAN, the conditional and pix2pix/CycleGAN entries, StyleGAN and truncation.
- Dirac-GAN (Mescheder 2018): use the 2-parameter analytic case for the R1 entry; its test checks the eigenvalues.
- Do not compute FID here; `evaluation` owns it. Plot samples and mode coverage counts instead.
