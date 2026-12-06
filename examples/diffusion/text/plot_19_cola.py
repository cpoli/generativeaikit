r"""
Continuous latent diffusion language models: Cola DLM (2026)
============================================================

Masked diffusion works on the tokens themselves. Guo, Zhao, Zhao and colleagues' Cola
DLM goes back to continuous Gaussian diffusion by changing the space: a text VAE
encodes a sequence into a continuous latent, a diffusion prior models the latents, and
the decoder turns a sampled latent back into tokens,

.. math::

   \mathcal L_{\text{VAE}} = -\mathbb E_{q(z \mid x)} \log p(x \mid z)
   + \beta\, \mathrm{KL}\big(q(z \mid x)\,\|\,\mathcal N(0, I)\big), \qquad
   x \sim p(x \mid z_0), \quad z_0 \sim p_\theta(z_0).

The text is generated as a whole, through a smooth space where every tool of image
diffusion (DDIM, guidance, few-step samplers) applies unchanged. The paper's prior is a
block-causal DiT over many latent blocks; here a sequence is one 16-dimensional latent,
the prior is an MLP, and both come from the ``cola`` checkpoint.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df, nn = generativeaikit.diffusion, generativeaikit.neural
data = generativeaikit.datasets.dyck(2000, 2, 12, seed=1).tokens
state = df.checkpoint_state("cola")
vae = df.TextVAE(4, 12, latent=16, hidden=128, rng=0)
vae.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("vae.")})
prior = df.ScoreMLP(16, 128, depth=3, rng=0)
prior.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("prior.")})
mean, std = state["mean"].astype(float), state["std"].astype(float)

# %%
# The latent space
# ----------------
# Held-out strings round-trip through the encoder means and greedy decoding.

z = df.encode_latents(vae, data)
recon = (df.decode_latents(vae, z) == data).all(1).mean()
print(f"{vae.num_parameters()} VAE parameters; exact reconstruction {recon:.3f}")
assert recon > 0.95

# %%
# Diffusion in the latent space
# -----------------------------
# Fifty DDIM steps with the prior, against decoding latents drawn from a Gaussian with
# the latents' own per-dimension mean and spread (no diffusion prior).

s = df.linear_schedule(200, 1e-4, 0.05)
samples = df.latent_sample(
    df.model_eps(prior, 200), vae, df.respace(s, 50), 1000, mean, std, np.random.default_rng(0)
)
gauss = df.decode_latents(vae, mean + std * np.random.default_rng(0).standard_normal((1000, 16)))
valid = {
    "data": df.dyck_valid(data).mean(),
    "Cola prior": df.dyck_valid(samples).mean(),
    "Gaussian latents": df.dyck_valid(gauss).mean(),
}
print(
    f"{prior.num_parameters()} prior parameters; valid fraction:",
    {k: round(float(v), 3) for k, v in valid.items()},
)
assert valid["Cola prior"] > 2 * valid["Gaussian latents"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_points(z[:, :2], axes[0])
axes[0].set_title("held-out latents (first two dims)")
plots.plot_tokens(samples[:20], axes[1])
axes[1].set_title("decoded samples")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Interpolate linearly between the latents of two held-out strings and decode eleven
# points along the line. How many intermediate strings are balanced?
#
# A worked solution is in :doc:`/exercises/diffusion`.
