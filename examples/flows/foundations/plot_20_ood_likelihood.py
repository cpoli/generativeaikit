r"""
Likelihood is not typicality (2019)
===================================

A flow reports an exact likelihood, so an input of low likelihood should be one the model has
not seen. Nalisnick, Matsukawa, Teh, Gorur and Lakshminarayanan tried it. Flows trained on
photographs of animals and vehicles gave *higher* likelihood to photographs of house numbers.
The other images were simpler, and for a Gaussian model :math:`p` the effect is a formula in
the covariances:

.. math:: \mathbb{E}_q[\log p] - \mathbb{E}_p[\log p]
   = \tfrac12 \operatorname{tr}\!\big[\Sigma_p^{-1} (\Sigma_p - \Sigma_q)\big] > 0
   \quad\text{when } \Sigma_q < \Sigma_p

with equal means. This example reproduces it on small images with
:func:`~generativeaikit.flows.gaussian_likelihood_gap` and a coupling flow, then tests
typicality instead with :func:`~generativeaikit.flows.typicality_scores`.
"""

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows

# %%
# The formula
# -----------
# A standard normal in 64 dimensions prefers data of half its standard deviation by 24 nats.
# Those points sit near the mode, where the density is highest and almost no sample falls.
gen = np.random.default_rng(0)
formula = flows.gaussian_likelihood_gap(np.eye(64), 0.25 * np.eye(64))
wide, narrow = gen.normal(size=(20000, 64)), 0.5 * gen.normal(size=(20000, 64))
measured = -0.5 * (narrow**2).sum(axis=1).mean() + 0.5 * (wide**2).sum(axis=1).mean()
print(f"gap {measured:.2f} nats measured, {formula:.2f} from the formula")
assert np.isclose(measured, formula, atol=0.5)

# %%
# The flow
# --------
# The training images are digits of varying contrast with sensor noise, in 16 grey levels. The
# other set shows coloured shapes turned to grey, with less contrast and less noise. The flow
# has never seen a shape.
levels = 16


def photograph(images, contrast, noise, seed):
    g = np.random.default_rng(seed)
    grey = 3 + contrast * images + noise * g.normal(size=images.shape)
    return np.clip(np.round(grey), 0, levels - 1)


def digits(n, seed):
    contrast = np.random.default_rng(seed + 100).uniform(5, 10, size=(n, 1))
    return photograph(
        datasets.digits(n, size=8, seed=seed).images.reshape(n, -1), contrast, 1.5, seed
    )


shapes = datasets.shapes(500, size=8, seed=2).images.mean(axis=-1).reshape(500, -1)
sets = {
    "digits (held out)": digits(500, 1),
    "shapes": photograph(shapes, 4, 1.0, 3),
    "white noise": gen.integers(0, levels, size=(500, 64)),
}
flow = flows.FlowSequence(flows.coupling_stack(64, 4, hidden=[128], seed=0))
flows.fit_dequantized(flow, digits(4000, 0), levels, steps=1200, lr=2e-3)
log_probs = {k: flows.dequantized_log_prob(flow, x, levels, seed=5).data for k, x in sets.items()}
for name, lp in log_probs.items():
    print(f"{name:18s} {lp.mean():7.1f} nats per image")
assert log_probs["shapes"].mean() > log_probs["digits (held out)"].mean() + 5

# %%
# Two detectors
# -------------
# The area under the ROC curve is the chance that a shape gets a higher anomaly score than a
# digit; 0.5 is guessing. Low likelihood does worse than guessing. A typicality test also flags
# likelihoods that are too high, and it works better on batches, whose mean has less noise.
known, fresh = log_probs["digits (held out)"][:250], log_probs["digits (held out)"][250:]


def auroc(anomalous, normal):
    return np.mean(anomalous[:, None] > normal[None, :])


result = {"low likelihood": auroc(-log_probs["shapes"], -fresh)}
for batch in (1, 5, 10):
    scores = [flows.typicality_scores(lp, known, batch) for lp in (log_probs["shapes"], fresh)]
    result[f"typicality, batch {batch}"] = auroc(*scores)
for name, area in result.items():
    print(f"{name:21s} AUROC {area:.2f}")
assert result["low likelihood"] < 0.3 and result["typicality, batch 10"] > 0.9

# %%
# The pictures
# ------------
# The reversal depends on the noise: shapes as noisy as the digits are no longer preferred.
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
tiles = [np.hstack(sets[k][:5].reshape(5, 8, 8)) for k in ("digits (held out)", "shapes")]
axes[0].imshow(np.vstack(tiles), cmap="gray", vmin=0, vmax=levels - 1)
axes[0].set(title="Digits (top) and shapes (bottom)", xticks=[], yticks=[])
bins = np.linspace(-180, -90, 46)
for name in ("digits (held out)", "shapes"):
    axes[1].hist(log_probs[name], bins=bins, alpha=0.6, label=name)
axes[1].set(
    xlabel="log-likelihood (nats)",
    ylabel="images",
    title="The unseen set scores higher",
    ylim=(0, 80),
)
axes[1].legend(loc="upper left")
axes[2].barh(list(result), list(result.values()))
axes[2].axvline(0.5, color="k", ls=":")
axes[2].invert_yaxis()
axes[2].set(xlim=(0, 1), xlabel="AUROC", title="Detecting the shapes")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# In the Gaussian case, how far must the narrow data be moved from the mean before the model
# stops preferring them?
#
# A worked solution is in :doc:`/exercises/flows`.
