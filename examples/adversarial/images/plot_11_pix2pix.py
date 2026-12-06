r"""
pix2pix: image-to-image translation with a conditional GAN (2017)
=================================================================

Phillip Isola, Jun-Yan Zhu, Tinghui Zhou and Alexei Efros turned many
"translate image A into image B" problems (labels to photos, edges to objects,
day to night) into a single recipe. A U-Net generator sees the input :math:`x`
and a *PatchGAN* discriminator judges pairs :math:`(x, y)` patch by patch:

.. math::

   G^* = \arg\min_G \max_D \; \mathbb{E}\big[\log D(x, y)\big]
   + \mathbb{E}\big[\log(1 - D(x, G(x)))\big]
   + \lambda \, \mathbb{E} \, \| y - G(x) \|_1 , \qquad \lambda = 100.

The L1 term gets the low frequencies right and the patch discriminator, whose
every logit sees only an :math:`N \times N` window, pushes local texture
towards realism.

Check the patch size, then translate outlines of 8x8 shapes back into filled
silhouettes, with and without the GAN term.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.adversarial.utils import outlines
from generativeaikit.adversarial.visualizers import plots

# %%
# The patch a logit sees
# ----------------------
# A stack of :math:`3 \times 3` convolutions with strides :math:`s_l` sees
# :math:`r = 1 + \sum_l 2 \prod_{j<l} s_j` input pixels. An independent check:
# backpropagate one centre logit of a random PatchGAN to its input and measure
# the support of the gradient.

D = adv.PatchDiscriminator(2, width=4, strides=(2,), rng=0)
x = nn.Tensor(np.random.default_rng(0).normal(size=(1, 2, 8, 8)), requires_grad=True)
logits = D.logit_map(x)
logits[0, 2, 2].backward()
rows, cols = np.nonzero(np.abs(x.grad[0]).sum(axis=0))
support = (rows.max() - rows.min() + 1, cols.max() - cols.min() + 1)
print(f"patch size {D.patch_size}, gradient support {support}, logit map {logits.shape}")
assert D.patch_size == adv.receptive_field([2, 1]) == 7
assert support == (7, 7)

# %%
# Outlines to silhouettes
# -----------------------
# The input is the one-pixel boundary of a shape's mask, the target the filled
# mask. Copying the input is already wrong on about 12% of pixels; the network
# must learn to fill the inside.

masks = (datasets.shapes(512, 8, seed=0).images.max(axis=-1) > 0).astype(np.float64)
inputs, targets = outlines(masks)[:, None], masks[:, None]
identity = np.abs(inputs - targets).mean()
runs = {
    "L1 only": adv.train_pix2pix(inputs, targets, steps=1000, gan=False, eval_size=64, seed=0),
    "L1 + GAN": adv.train_pix2pix(inputs, targets, steps=1000, gan=True, eval_size=64, seed=0),
}
print(f"identity: L1 {identity:.3f}")
for name, r in runs.items():
    wrong = np.mean((r.outputs > 0.5) != targets[:64])
    print(f"{name:>9}: L1 {np.abs(r.outputs - targets[:64]).mean():.3f}, wrong pixels {wrong:.2%}")
    assert np.abs(r.outputs - targets[:64]).mean() < identity / 2
    assert wrong < 0.02
assert np.all(runs["L1 only"].d_losses == 0) and np.all(runs["L1 + GAN"].d_losses > 0)

# %%
# Both runs fill the shapes; on binary silhouettes the L1 loss alone is nearly
# enough, and the GAN term matters more for textures, where L1 averages
# plausible outputs into blur.

fig, axes = plt.subplots(1, 4, figsize=(15, 4))
plots.plot_image_grid(inputs[:16], columns=4, ax=axes[0])
axes[0].set_title("input outline")
plots.plot_image_grid(runs["L1 + GAN"].outputs[:16], columns=4, ax=axes[1])
axes[1].set_title("pix2pix output")
plots.plot_image_grid(targets[:16], columns=4, ax=axes[2])
axes[2].set_title("target")
plots.plot_curves({k: r.l1 for k, r in runs.items()}, smooth=20, ax=axes[3])
axes[3].set_ylabel("L1")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Run the GAN-only version (``l1_weight=0``) and compare the outputs with the
# targets. Which outputs look like silhouettes, and which match their input?
#
# A worked solution is in :doc:`/exercises/adversarial`.
