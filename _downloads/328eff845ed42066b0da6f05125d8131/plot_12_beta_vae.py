r"""
β-VAE (2017)
============

Higgins et al. weighted the KL term of the ELBO by :math:`\beta > 1`:

.. math::

    \mathcal L_\beta(x) = \mathbb E_{q(z \mid x)}[\log p(x \mid z)]
    - \beta \, \mathrm{KL}(q(z \mid x) \,\|\, \mathcal N(0, I)).

A larger :math:`\beta` buys a cheaper code (lower rate, the KL) with a worse
reconstruction (higher distortion), and they argued that the pressure towards a
factorised posterior makes each latent follow one generating factor. They scored this
with a linear classifier that must tell, from code differences, which factor a batch of
image pairs shared.

Sprites here are one Gaussian blob with three independent factors (column, row,
scale). The rate-distortion trade-off is exact and monotone. The disentanglement
score is noisier: at this scale its spread across seeds exceeds the effect of
:math:`\beta`, the caution Locatello et al. (2019) raised for unsupervised
disentanglement in general.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.visualizers import plot_image_grid

# %%
# Rate against distortion
# -----------------------
# One 4-d latent VAE per :math:`\beta`, all from the same initialisation.

data = ae.sprites(1024, seed=0)
x = data.images.reshape(len(data.images), -1)
print("factor levels (column, row, scale):", data.levels)
betas = [0.5, 1.0, 2.0, 4.0, 8.0]
rate, distortion, active, models = [], [], [], {}
for beta in betas:
    model = ae.VAE(64, 4, hidden=(32,), likelihood="gaussian", noise_var=0.05, rng=0)
    run = ae.train_vae(model, x, 1500, lr=1e-2, batch_size=64, beta=beta, seed=0)
    rate.append(run.kl[-50:].mean())
    distortion.append(run.reconstruction[-50:].mean())
    active.append(ae.active_units(model, x))
    models[beta] = model
    print(f"beta={beta:<4}: rate {rate[-1]:5.2f} nats, distortion {distortion[-1]:6.2f},"
          f" active units {active[-1]}")  # fmt: skip
assert np.all(np.diff(rate) < 0) and np.all(np.diff(distortion) > 0)
assert active[-1] < active[0]

# %%
# The disentanglement score across seeds
# --------------------------------------
# Five seeds at :math:`\beta = 1` and :math:`\beta = 4`, each scored on 400 batches of 4
# pairs. Chance is :math:`1/3`.

scores = {}
for beta in (1.0, 4.0):
    scores[beta] = []
    for seed in range(5):
        model = ae.VAE(64, 4, hidden=(32,), likelihood="gaussian", noise_var=0.05, rng=seed)
        ae.train_vae(model, x, 1500, lr=1e-2, batch_size=64, beta=beta, seed=seed)
        scores[beta].append(ae.disentanglement_score(model.posterior_mean, 400, pairs=4, seed=0))
    print(f"beta={beta}: scores {np.round(scores[beta], 2)}, mean {np.mean(scores[beta]):.3f}")
spread = max(np.ptp(s) for s in scores.values())
effect = abs(np.mean(scores[4.0]) - np.mean(scores[1.0]))
print(f"seed spread {spread:.2f} vs beta effect {effect:.2f}")
assert min(min(s) for s in scores.values()) > 1 / 3 + 0.1
assert spread > effect

# %%
# Latent traversals
# -----------------
# Each row sweeps one coordinate of the :math:`\beta = 4` code from -2 to 2 around one
# sprite, holding the others at its posterior mean. An inactive coordinate leaves the
# image unchanged.

values = np.linspace(-2, 2, 7)
traversal = np.stack([ae.latent_traversal(models[4.0], x[0], d, values) for d in range(4)])

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
left.plot(rate, distortion, "o-", color="#2563eb")
for b, r, d in zip(betas, rate, distortion, strict=True):
    left.annotate(f"β={b}", (r, d), textcoords="offset points", xytext=(4, 4))
left.set(xlabel="rate: KL (nats)", ylabel="distortion: -E log p(x|z)",
         title="rate-distortion")  # fmt: skip
plot_image_grid(traversal.reshape(4, 7, 8, 8), vmax=float(traversal.max()),
                title="traversals, β = 4", ax=right)  # fmt: skip
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The Gaussian likelihood's ``noise_var`` scales the distortion term, so it trades
# against :math:`\beta`. Show that ``VAE(..., noise_var=0.1)`` at :math:`\beta = 1` and
# ``noise_var=0.05`` at :math:`\beta = 2` have the same optimum, up to a constant.
#
# A worked solution is in :doc:`/exercises/autoencoders`.
