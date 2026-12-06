# S09: `diffusion` (wave 2)

Follow `prompts/_domain.md` with `<name>` = `diffusion`.

**Allowed imports:** `neural`, `datasets` (2D, images, text).

**Notes:**
- Put the core theory on 2D data, where the exact score of a Gaussian mixture is known: test learned scores against it, and test that DDIM inversion round-trips.
- Images (16×16 shapes) for DDPM, guidance, latent diffusion (with a small conv AE you write locally) and DiT. Use checkpoints if needed.
- D3PM, masked diffusion LMs (LLaDA) and the 2026 continuous latent diffusion LM entry: run them on `datasets` grammars or short Shakespeare windows. The 2026 entry is [check]: confirm it or swap it.
- Leave Langevin's equation to physicskit and only cross-link it; your entry is about using Langevin as a sampler.
