r"""
Diffusion transformers (2022)
=============================

Peebles and Xie replaced the U-Net with a plain vision transformer. The (latent) image
is cut into :math:`p \times p` patches, each patch becomes a token, and the timestep and
class condition every block through *adaLN-Zero*: a layer norm whose scale and shift,
plus a gate on each residual branch, are regressed from the conditioning vector
:math:`c` and initialized so every block starts as the identity,

.. math::

   h \leftarrow h + \alpha(c) \odot \operatorname{Attn}\big(
   \operatorname{LN}(h)\,(1 + \gamma(c)) + \beta(c)\big), \qquad \alpha = 0 \text{ at init}.

Their main finding was that sample quality tracks the transformer's compute, so
diffusion could inherit the scaling behaviour of language models. Here a three-block
DiT with 2x2 patches (64 tokens) is compared with the U-Net, both from checkpoints.
"""

# %%
import time

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df, nn = generativeaikit.diffusion, generativeaikit.neural
shapes = generativeaikit.datasets.shapes(512, 16, seed=1)
x, y = shapes.images.transpose(0, 3, 1, 2) * 2 - 1, shapes.shape
s = df.linear_schedule(200, 1e-4, 0.05)
dit = df.TinyDiT(3, 16, patch=2, d=48, layers=3, heads=4, n_classes=4, rng=0)
dit.load_state_dict(df.checkpoint_state("dit"))
unet = df.ConvDenoiser(3, width=24, n_classes=4, rng=0)
unet.load_state_dict(df.checkpoint_state("ddpm_shapes"))

# %%
# Held-out denoising loss
# -----------------------
# Both networks were trained with the same loss, schedule and data budget. On held-out
# images the transformer predicts the noise better; it also has twice the parameters.

loss = {}
for name, net in (("U-Net", unet), ("DiT", dit)):
    with nn.no_grad():
        runs = [df.ddpm_loss(net, x, s, np.random.default_rng(k), y=y).item() for k in range(3)]
    loss[name] = float(np.mean(runs))
    print(f"{name:>5}: {net.num_parameters()} parameters, held-out loss {loss[name]:.4f}")
assert loss["DiT"] < loss["U-Net"]

# %%
# Class-conditional samples
# -------------------------
# Fifty DDIM steps; each row asks for one shape class (circle, square, triangle, bar).

labels = np.repeat(np.arange(4), 4)
start = time.perf_counter()
out = df.ddim_sample(
    df.model_eps(dit, 200, labels),
    np.random.default_rng(0).standard_normal((16, 3, 16, 16)),
    df.respace(s, 50),
)
print(f"16 DiT samples in {time.perf_counter() - start:.2f} s")
samples = out.x.clip(-1, 1)
foreground = {"data": (x.max(1) > -0.5).mean(), "DiT": (samples.max(1) > -0.5).mean()}
print("foreground fraction:", {k: round(float(v), 3) for k, v in foreground.items()})
assert abs(foreground["DiT"] - foreground["data"]) < 0.1

fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
plots.plot_images(
    x[np.argsort(y, kind="stable")][np.r_[0:4, 128:132, 256:260, 384:388]], axes[0], cols=4
)
axes[0].set_title("data, by class")
plots.plot_images(samples, axes[1], cols=4)
axes[1].set_title("DiT samples, by class")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Check the adaLN-Zero claim: build a fresh ``TinyDiT`` and show that, before any
# training, every block maps its input to itself, so the untrained network's output
# does not depend on the class label.
#
# A worked solution is in :doc:`/exercises/diffusion`.
