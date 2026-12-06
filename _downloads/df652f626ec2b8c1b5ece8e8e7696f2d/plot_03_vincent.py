r"""
Vincent's denoising score matching (2011)
=========================================

Vincent connected denoising autoencoders to score matching. Corrupt the data with
:math:`\tilde x = x + \sigma z` and regress the model on the score of the corruption
kernel:

.. math::

   \tfrac12\mathbb E\,\big\|s_\theta(\tilde x) - \nabla_{\tilde x}\log q(\tilde x\mid x)\big\|^2,
   \qquad \nabla_{\tilde x}\log q(\tilde x\mid x) = -\frac{\tilde x - x}{\sigma^2}.

Up to a constant this equals the Fisher divergence to the noised density
:math:`q_\sigma = p * N(0, \sigma^2 I)`. Unlike Hyvärinen's objective it needs no second
derivatives of the model, so it scales to neural networks. The price is that it learns
the score of :math:`q_\sigma`, not of :math:`p`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df, nn = generativeaikit.diffusion, generativeaikit.neural
rng = np.random.default_rng(0)

# %%
# It targets the smoothed density
# -------------------------------
# For a polynomial score the denoising objective is plain least squares. On a bimodal
# mixture its fit agrees with implicit score matching run on noisy samples, and both are
# closer to the noised score :math:`\nabla\log q_\sigma` than to the clean one.

m = df.GaussianMixture(np.array([[-1.5, 0.0], [1.5, 0.0]]), np.ones(2) / 2, 0.5)
x = m.sample(20000, 1)[0]
sigma = 0.5
q = m.noised(1.0, sigma)
dsm = df.dsm_fit(x, sigma, rng, degree=4, draws=4)
ism = df.ism_fit(x + sigma * rng.standard_normal(x.shape), 4)
probe = q.sample(4000, 2)[0]


def err(score):
    return float(np.abs(score - df.polynomial_score(dsm, probe)).mean())


print(f"|DSM - ISM on noisy data| {err(df.polynomial_score(ism, probe)):.3f}")
print(f"|DSM - noised score|      {err(q.score(probe)):.3f}")
print(f"|DSM - clean score|       {err(m.score(probe)):.3f}")
assert err(df.polynomial_score(ism, probe)) < 0.05
assert err(q.score(probe)) < 0.5 * err(m.score(probe))

# %%
# A neural score
# --------------
# The same objective trains a network. ``df.dsm_loss`` with a single noise level is
# Vincent's loss, weighted by :math:`\sigma^2`; the network outputs
# :math:`F = \sigma s_\theta`. On the eight-mode ring it learns the score of the ring
# convolved with :math:`N(0, 0.3^2 I)`, which is exact here.

a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
data = generativeaikit.datasets.gaussian_mixture(20000, k=8, radius=2.0, scale=0.2, seed=0).x
level = np.array([0.3])
net = df.ScoreMLP(2, 64, depth=3, rng=0)
noise = np.random.default_rng(1)
res = nn.train(
    net,
    lambda r: data[r.integers(0, len(data), 256)],
    lambda model, batch: df.dsm_loss(model, batch, level, noise),
    nn.Adam(net.parameters(), lr=5e-3),
    1000,
    seed=0,
    log_every=100,
    schedule=lambda s: nn.cosine(s, 5e-3, 1000),
)
score = df.model_score(net)
target = ring.noised(1.0, 0.3)
xs = target.sample(4000, 3)[0]
rel = np.linalg.norm(score(xs, 0.3) - target.score(xs)) / np.linalg.norm(target.score(xs))
print(f"{net.num_parameters()} parameters, relative score error {rel:.3f}")
assert rel < 0.15

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
plots.plot_points(xs[:800], axes[0], title=r"learned $s_\theta(x, 0.3)$ over $q_{0.3}$")
plots.plot_score_field(target.score, axes[0], lim=3, n=13, color="0.7")
plots.plot_score_field(lambda z: score(z, 0.3), axes[0], lim=3, n=13)
plots.plot_curve(np.array(res.log_losses), axes[1], x=np.array(res.log_steps), label="DSM loss")
axes[1].set_xlabel("step")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The DSM loss never reaches zero: its minimum is the conditional variance of the
# target. Compute the loss of the exact noised score on the ring at :math:`\sigma = 0.3`
# and compare it with the trained network's final loss.
#
# A worked solution is in :doc:`/exercises/diffusion`.
