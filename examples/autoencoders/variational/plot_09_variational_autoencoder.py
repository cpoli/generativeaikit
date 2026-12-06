r"""
Variational autoencoder (2013)
==============================

Kingma and Welling (and, independently, Rezende, Mohamed and Wierstra) trained a
latent variable model :math:`p_\theta(x \mid z) p(z)` together with an encoder
:math:`q_\phi(z \mid x)` by maximising the evidence lower bound

.. math::

    \log p_\theta(x) \ge \mathcal L(x) =
    \mathbb E_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)]
    - \mathrm{KL}(q_\phi(z \mid x) \,\|\, p(z)),

with the reparameterisation :math:`z = \mu + \sigma \odot \varepsilon`,
:math:`\varepsilon \sim \mathcal N(0, I)`, so the gradient flows through the sample.
Two tiny models have an exact :math:`\log p(x)`: a linear-Gaussian decoder (the marginal
is Gaussian) and a one-dimensional latent (quadrature). A third model learns a 2-d
map of seven-segment digits.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit import neural as nn
from generativeaikit.autoencoders.utils.linalg import linear_gaussian_log_likelihood
from generativeaikit.autoencoders.visualizers import plot_curves, plot_image_grid, plot_latents
from generativeaikit.datasets import digits

# %%
# The reparameterisation trick
# ----------------------------
# :math:`z = \mu + e^{\log\sigma^2 / 2}\varepsilon` is differentiable in both
# :math:`\mu` and :math:`\log\sigma^2`; finite differences agree with the tape.

eps = np.array([0.3, -1.2])
inputs = [nn.Tensor([0.1, 0.4], requires_grad=True), nn.Tensor([-0.2, 0.5], requires_grad=True)]
check = nn.gradcheck(lambda m, v: ae.reparameterize(m, v, eps) ** 2, inputs)
print(f"gradcheck passed: {check.passed}, max error {check.max_abs_error:.1e}")
assert check.passed

# %%
# A linear-Gaussian VAE against its exact likelihood
# --------------------------------------------------
# With a linear decoder, :math:`p(x) = \mathcal N(b, WW^\top + \sigma^2 I)` in closed
# form (probabilistic PCA), so the bound can be compared with the truth.

rng = np.random.default_rng(0)
w_true = rng.standard_normal((4, 2))
x = rng.standard_normal((256, 2)) @ w_true.T + 0.3 * rng.standard_normal((256, 4)) + 0.5
linear = ae.VAE(4, 2, likelihood="gaussian", noise_var=0.09, rng=0)
run = ae.train_vae(linear, x, 1500, lr=0.02, batch_size=64)
layer = linear.decoder.layers[0]
exact = linear_gaussian_log_likelihood(x, layer.weight.data.T, layer.bias.data, 0.09).mean()
bound = ae.elbo(linear, x, n_samples=200).mean()
print(f"ELBO {bound:.4f} <= exact log p(x) {exact:.4f}   gap {exact - bound:.4f} nats")
assert bound < exact and exact - bound < 0.15

# %%
# A one-dimensional latent against quadrature
# -------------------------------------------
# For :math:`z \in \mathbb R` the integral :math:`\int p(x \mid z) p(z)\,dz` is a sum
# over a fine grid. The probabilities of all 16 binary images sum to one, and a
# 4000-sample importance estimate agrees with the grid.

patterns = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 1, 0]], dtype=float)
tiny = ae.VAE(4, 1, hidden=(8,), rng=0)
ae.train_vae(tiny, np.repeat(patterns, 20, axis=0), 400, lr=0.03)


def quadrature(model, x):
    grid = np.linspace(-8, 8, 4001)
    probs = model.mean(grid[:, None])
    log_joint = (
        x @ np.log(probs).T + (1 - x) @ np.log1p(-probs).T - 0.5 * (grid**2 + np.log(2 * np.pi))
    )
    top = log_joint.max(axis=1, keepdims=True)
    return np.log(np.exp(log_joint - top).sum(axis=1) * (grid[1] - grid[0])) + top[:, 0]


every = np.array([[(i >> b) & 1 for b in range(4)] for i in range(16)], dtype=float)
total = np.exp(quadrature(tiny, every)).sum()
grid_ll = quadrature(tiny, patterns)
mc_ll = ae.iwae_bound(tiny, patterns, k=4000, seed=1)
tiny_elbo = ae.elbo(tiny, patterns, n_samples=4000, seed=1)
print(f"sum over 16 images: {total:.6f}")
for p, g, m, e in zip(patterns, grid_ll, mc_ll, tiny_elbo, strict=True):
    print(f"{p.astype(int)}  quadrature {g:7.4f}  Monte Carlo {m:7.4f}  ELBO {e:7.4f}")
assert abs(total - 1) < 1e-6
assert np.abs(mc_ll - grid_ll).max() < 0.02 and np.all(tiny_elbo < grid_ll)

# %%
# A latent map of digits
# ----------------------
# A 2-d latent on 8x8 seven-segment digits: the posterior means cluster by digit, and
# decoding a grid of latent points sweeps between them.

data = digits(512, seed=0)
images = data.images.reshape(512, -1)
model = ae.VAE(64, 2, hidden=(32,), rng=0)
history = ae.train_vae(model, images, 2000, lr=1e-2, batch_size=64)
print(f"negative ELBO: {history.losses[:50].mean():.1f} -> {history.losses[-50:].mean():.1f}")
assert history.losses[-50:].mean() < 0.8 * history.losses[:50].mean()

z = model.posterior_mean(images)
grid = np.linspace(-2, 2, 7)
decoded = model.mean(np.array([[a, b] for b in grid[::-1] for a in grid]))

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
steps = np.arange(1, len(history.losses) + 1)
plot_curves({"-ELBO": (steps, history.losses)}, ylabel="nats per image", ax=axes[0])
plot_latents(z, data.labels, title="posterior means", ax=axes[1])
plot_image_grid(decoded.reshape(7, 7, 8, 8), title="decoded latent grid", ax=axes[2])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train the linear-Gaussian VAE with ``noise_var=0.5`` instead of the true 0.09. Does the
# ELBO still close on the exact log-likelihood of the model it learned? Why can the
# bound be tight while the model itself is wrong?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
