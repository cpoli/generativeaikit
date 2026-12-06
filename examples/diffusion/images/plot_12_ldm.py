r"""
Latent diffusion models (2022)
==============================

Rombach, Blattmann, Lorenz, Esser and Ommer moved diffusion out of pixel space. An
autoencoder, trained once, compresses images to a small latent grid that keeps their
perceptual content; the diffusion model runs on the latents, and the decoder renders
the result:

.. math::

   z = \mathcal E(x), \qquad
   \mathcal L_{\text{LDM}} = \mathbb E_{z, \varepsilon, t}
   \big\|\varepsilon - \varepsilon_\theta(\sqrt{\bar\alpha_t}\,z
   + \sqrt{1 - \bar\alpha_t}\,\varepsilon,\ t)\big\|^2,
   \qquad x = \mathcal D(z_0).

The expensive network now sees far fewer dimensions, so training and sampling get
cheaper, and the autoencoder absorbs the imperceptible detail. Here a small
convolutional autoencoder maps 16x16x3 shapes to a 4x4x4 latent (12 times fewer
numbers), and an MLP denoiser works on the flattened, normalized latents. Both come from
the ``ldm`` checkpoint.
"""

# %%
import time

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df, nn = generativeaikit.diffusion, generativeaikit.neural
shapes = generativeaikit.datasets.shapes(512, 16, seed=1)
x = shapes.images.transpose(0, 3, 1, 2) * 2 - 1
state = df.checkpoint_state("ldm")
ae = df.ConvAutoencoder(3, latent=4, width=16, rng=0)
ae.load_state_dict({k[3:]: v for k, v in state.items() if k.startswith("ae.")})
prior = df.ScoreMLP(64, 128, depth=3, rng=0)
prior.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("prior.")})

# %%
# The first stage
# ---------------
# On held-out images the autoencoder's reconstruction error is about a tenth of the
# pixel variance: blurred edges, but the right shape, place and colour.

with nn.no_grad():
    rec = ae(nn.Tensor(x)).data
mse = float(((rec - x) ** 2).mean())
print(
    f"{ae.num_parameters()} AE parameters; reconstruction MSE {mse:.4f}, "
    f"pixel variance {x.var():.4f}"
)
assert mse < 0.15 * x.var()

# %%
# Diffusion in the latent space
# -----------------------------
# Fifty DDIM steps on the 64-dimensional latent, then one decoder pass. Compare the time
# with the pixel-space U-Net (``ddpm_shapes``) on the same number of images.

s = df.linear_schedule(200, 1e-4, 0.05)
start = time.perf_counter()
z = df.ddim_sample(
    df.model_eps(prior, 200), np.random.default_rng(0).standard_normal((16, 64)), df.respace(s, 50)
).x
with nn.no_grad():
    latent = nn.Tensor((z * state["std"] + state["mean"]).reshape(16, 4, 4, 4))
    samples = ae.decode(latent).data.clip(-1, 1)
t_latent = time.perf_counter() - start

unet = df.ConvDenoiser(3, width=24, n_classes=4, rng=0)
unet.load_state_dict(df.checkpoint_state("ddpm_shapes"))
start = time.perf_counter()
df.ddim_sample(
    df.model_eps(unet, 200, 4),
    np.random.default_rng(0).standard_normal((16, 3, 16, 16)),
    df.respace(s, 50),
)
t_pixel = time.perf_counter() - start
print(f"16 samples: latent {t_latent:.3f} s, pixel space {t_pixel:.3f} s")
foreground = {"data": (x.max(1) > -0.5).mean(), "LDM": (samples.max(1) > -0.5).mean()}
print("foreground fraction:", {k: round(float(v), 3) for k, v in foreground.items()})
assert t_latent < t_pixel / 3 and abs(foreground["LDM"] - foreground["data"]) < 0.1

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
plots.plot_images(x[:16], axes[0], cols=4)
axes[0].set_title("held-out images")
plots.plot_images(rec[:16], axes[1], cols=4)
axes[1].set_title("autoencoder reconstructions")
plots.plot_images(samples, axes[2], cols=4)
axes[2].set_title("latent diffusion samples")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The prior works on normalized latents. Sample without the normalization (use mean 0
# and standard deviation 1 when decoding). What happens to the images, and why does
# Rombach et al.'s scale factor matter?
#
# A worked solution is in :doc:`/exercises/diffusion`.
