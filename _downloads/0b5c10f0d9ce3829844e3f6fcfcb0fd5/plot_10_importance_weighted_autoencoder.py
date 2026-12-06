r"""
Importance-weighted autoencoder (2015)
======================================

Burda, Grosse and Salakhutdinov tightened the ELBO by averaging :math:`k` importance
weights inside the logarithm:

.. math::

    \mathcal L_k(x) = \mathbb E_{z_1, \dots, z_k \sim q(z \mid x)}
    \left[\log \frac1k \sum_{i=1}^k \frac{p(x, z_i)}{q(z_i \mid x)}\right],
    \qquad \mathcal L_1 = \mathcal L \le \mathcal L_k \le \mathcal L_{k+1}
    \to \log p(x).

As an estimator it measures a trained model's log-likelihood; as a training objective
it lets the encoder be a worse fit to the posterior without paying for it, so the
decoder can model the data better.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.visualizers import plot_curves
from generativeaikit.datasets import digits

# %%
# The bound tightens with k
# -------------------------
# On a one-dimensional latent the exact log-likelihood is a quadrature. The bound rises
# monotonically in :math:`k` towards it.

patterns = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 1, 0]], dtype=float)
tiny = ae.VAE(4, 1, hidden=(8,), rng=0)
ae.train_vae(tiny, np.repeat(patterns, 20, axis=0), 400, lr=0.03)
grid = np.linspace(-8, 8, 4001)
probs = tiny.mean(grid[:, None])
log_joint = patterns @ np.log(probs).T + (1 - patterns) @ np.log1p(-probs).T
log_joint = log_joint - 0.5 * (grid**2 + np.log(2 * np.pi))
exact = np.log(np.exp(log_joint).sum(axis=1) * (grid[1] - grid[0])).mean()

ks = [1, 2, 5, 10, 50, 200, 1000]
bounds = [ae.iwae_bound(tiny, np.repeat(patterns, 200, axis=0), k=k, seed=0).mean() for k in ks]
for k, b in zip(ks, bounds, strict=True):
    print(f"k={k:<5d} L_k = {b:.4f}   gap {exact - b:.4f}")
print(f"exact log p(x) = {exact:.4f}")
assert np.all(np.diff(bounds) > -2e-3) and bounds[-1] <= exact + 5e-3
assert exact - bounds[0] > 10 * (exact - bounds[-1])

# %%
# Training on the tighter bound
# -----------------------------
# Two VAEs with a 6-d latent on seven-segment digits, one trained on the ELBO and one on
# :math:`\mathcal L_5`, both judged by :math:`\mathcal L_{500}` on held-out digits.

train = digits(512, seed=0).images.reshape(512, -1)
test = digits(256, seed=1).images.reshape(256, -1)
models, runs = {}, {}
for objective in ("elbo", "iwae"):
    models[objective] = ae.VAE(64, 6, hidden=(32,), rng=0)
    runs[objective] = ae.train_vae(models[objective], train, 1000, lr=1e-2, batch_size=64,
                                   objective=objective, k=5, seed=0)  # fmt: skip
scores = {}
for objective, model in models.items():
    scores[objective] = (ae.elbo(model, test, n_samples=50).mean(),
                         ae.iwae_bound(model, test, k=500).mean())  # fmt: skip
    print(f"{objective:>4}-trained: test ELBO {scores[objective][0]:7.2f}"
          f"   test L_500 {scores[objective][1]:7.2f}")  # fmt: skip
# The IWAE model has the better likelihood, its ELBO is worse: the encoder is looser.
assert scores["iwae"][1] > scores["elbo"][1]
assert scores["iwae"][0] < scores["elbo"][0]

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
plot_curves({"L_k": (ks, bounds)}, reference=float(exact), reference_label="quadrature",
            xlabel="k", ylabel="mean bound (nats)", logx=True, ax=left)  # fmt: skip
names = ["ELBO-trained", "IWAE-trained"]
x = np.arange(2)
right.bar(x - 0.2, [scores["elbo"][0], scores["iwae"][0]], 0.4, label="test ELBO")
right.bar(x + 0.2, [scores["elbo"][1], scores["iwae"][1]], 0.4, label="test $L_{500}$")
right.set(xticks=x, xticklabels=names, ylabel="nats per image", ylim=(-16, -6))
right.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train a third model on :math:`\mathcal L_{50}`. Does its test :math:`\mathcal L_{500}`
# keep improving on the :math:`\mathcal L_5` model, and what happens to its test ELBO?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
