r"""
VQ-VAE (2017)
=============

Van den Oord, Vinyals and Kavukcuoglu replaced the Gaussian code of a VAE by the
nearest of :math:`K` learned codebook vectors, :math:`z_q = e_k` with
:math:`k = \arg\min_j \|z_e - e_j\|`. The argmin has no gradient, so the decoder's
gradient is copied straight through to the encoder, and two extra terms train the
codebook and keep the encoder committed to it:

.. math::

    \mathcal L = \|x - D(z_e + \mathrm{sg}[z_q - z_e])\|^2
    + \|\mathrm{sg}[z_e] - e_k\|^2 + \beta \|z_e - \mathrm{sg}[e_k]\|^2,

where :math:`\mathrm{sg}` stops the gradient. With a uniform prior the KL term is the
constant :math:`\log K` per code. Codebook *usage* is the practical diagnostic: its
perplexity :math:`\exp H(k)` ranges from 1 (one code used) to :math:`K`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit import neural as nn
from generativeaikit.autoencoders.visualizers import (
    plot_codebook_usage,
    plot_curves,
    plot_image_grid,
    plot_quantization,
)
from generativeaikit.datasets import digits

# %%
# The straight-through estimator
# ------------------------------
# A 1-d quantiser with five codes. The forward pass is a staircase; the backward pass
# treats it as the identity, so every input receives the upstream gradient unchanged.

vq = ae.VectorQuantizer(5, 1, rng=0)
vq.codebook.weight.data[:] = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
z = nn.Tensor(np.linspace(-2.5, 2.5, 201)[:, None], requires_grad=True)
z_q = nn.Tensor(vq.codebook.weight.data[vq.nearest(z.data)])
out = ae.straight_through(z, z_q)
out.sum().backward()
assert np.array_equal(out.data, z_q.data) and np.allclose(z.grad, 1.0)
print("forward = nearest code, backward = identity: checked on 201 inputs")

# %%
# A VQ-VAE on digits
# ------------------
# Four codes of dimension 4 per image from a codebook of 16: at most
# :math:`4 \log_2 16 = 16` bits per image.

x = digits(512, seed=0).images.reshape(512, -1)
model = ae.VQVAE(64, n_latents=4, codebook_size=16, rng=0)
print(f"parameters: {model.num_parameters():,}")
run = ae.train_vqvae(model, x, 1500, lr=3e-3, batch_size=64)
baseline = ((x - x.mean(axis=0)) ** 2).sum(axis=1).mean()
error = ((model.reconstruct(x) - x) ** 2).sum(axis=1).mean()
codes = model.encode(x)
final = ae.codebook_perplexity(codes.ravel(), 16)
print(f"squared error {error:.2f} vs {baseline:.2f} for the mean image")
print(f"codebook perplexity {final:.1f} of 16, {len(np.unique(codes, axis=0))} distinct codes")
assert error < 0.3 * baseline and final > 6

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
plot_quantization(z.data[:, 0], z_q.data[:, 0], z.grad[:, 0], ax=axes[0, 0])
axes[0, 0].set_title("straight-through quantiser")
steps = np.arange(1, 1501)
plot_curves({"batch perplexity": (steps, run.perplexity)}, reference=16.0,
            reference_label="K = 16", ylabel="perplexity", ax=axes[0, 1])  # fmt: skip
plot_codebook_usage(run.usage, ax=axes[1, 0])
pairs = np.stack([x[:8].reshape(8, 8, 8), model.reconstruct(x[:8]).reshape(8, 8, 8)])
plot_image_grid(pairs, vmax=1.0, title="digits (top) and reconstructions", ax=axes[1, 1])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train with ``codebook_size=64``. How many codes stay dead, and does the reconstruction
# improve? Re-initialise each dead code to a random encoder output every 100 steps and
# compare the perplexity.
#
# A worked solution is in :doc:`/exercises/autoencoders`.
