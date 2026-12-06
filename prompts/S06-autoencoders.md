# S06: `autoencoders` (wave 2)

Follow `prompts/_domain.md` with `<name>` = `autoencoders`.

**Allowed imports:** `neural`, `datasets` (images, 2D).

**Notes:**
- Boltzmann machines and RBMs: train on 4×4 or 8×8 binary images with CD-k. Exact partition functions are tractable at about 16 visible units; use them in tests.
- Linear AE = PCA (Bourlard–Kamp): a test compares the learned subspace with an SVD.
- VAE: test the ELBO against a Monte-Carlo log-likelihood on a tiny model; show posterior collapse with and without KL annealing on a small text VAE.
- VQ-VAE: straight-through estimator and codebook usage plots. `multimodal` will import the VQ-VAE, so keep its API clean.
