r"""
Ladder VAE (2016)
=================

A VAE can stack several layers of latents, so that the upper layers give the lower ones a
flexible prior. Trained directly, most of the layers end up unused. Sønderby and colleagues
changed two things. Inference runs from the top down, and merges the evidence from the
data with the prediction of the layer above, each weighted by its precision:

.. math::

    \mu = \frac{\hat\mu\, \hat\sigma^{-2} + \mu_p\, \sigma_p^{-2}}{\hat\sigma^{-2} + \sigma_p^{-2}},
    \qquad \sigma^{-2} = \hat\sigma^{-2} + \sigma_p^{-2} .

And the information costs are phased in during a *warm-up*. NVAE and the very deep VAE
(both 2020) scaled this top-down design to dozens of layers and photographs.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.visualizers import plot_image_grid
from generativeaikit.datasets import digits

x = digits(3000, size=8, seed=0).images.reshape(3000, -1).astype(float)


def fit(top_down, warmup, seed):
    """Train four layers of eight latents; return the model, its bound and the layer costs."""
    model = ae.LadderVAE(64, (8, 8, 8, 8), hidden=32, top_down=top_down, rng=seed)
    run = ae.train_ladder_vae(model, x, steps=2000, warmup=warmup, lr=3e-3, seed=seed)
    return model, model.bound(x, n_samples=5), run.kl[-200:].mean(axis=0)


# %%
# Ladder against bottom-up inference
# ----------------------------------
# Both models have the same generative network, and both get a warm-up of 1,000 steps. The
# bound is in nats per image; higher is better.

ladder = [fit(True, 1000, seed) for seed in range(3)]
plain = [fit(False, 1000, seed) for seed in range(3)]
print("ladder:   ", [round(bound, 2) for _, bound, _ in ladder])
print("bottom-up:", [round(bound, 2) for _, bound, _ in plain])
assert np.mean([b for _, b, _ in ladder]) > np.mean([b for _, b, _ in plain])

# %%
# Warm-up is not optional
# -----------------------
# Without it, the ladder's upper layers switch off at the start: copying the prior is the
# quickest way to lower the cost. The cost of a layer is the information it carries.

cold = fit(True, 0, 0)
print("cost per layer, bottom to top (nats)")
print("  ladder, warm-up:   ", ladder[0][2].round(2))
print("  ladder, no warm-up:", cold[2].round(2))
assert cold[2][1:].sum() < 0.3 < ladder[0][2][1:].sum()

# %%
# The gain is small here, a fraction of a nat, because the digits are simple: even the
# bottom-up model is close. The papers' large gains came from many more layers and from
# natural images.

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for name, runs, colour in [("ladder", ladder, "#2563eb"), ("bottom-up", plain, "#dc2626")]:
    axes[0].plot(range(3), [b for _, b, _ in runs], "o-", color=colour, label=name)
axes[0].set(xlabel="seed", ylabel="bound (nats)", xticks=range(3), title="with warm-up")
axes[0].legend()
layers = np.arange(1, 5)
axes[1].bar(layers - 0.2, ladder[0][2], 0.4, color="#2563eb", label="warm-up")
axes[1].bar(layers + 0.2, cold[2], 0.4, color="#94a3b8", label="no warm-up")
axes[1].set(xlabel="layer (1 is next to the data)", ylabel="cost (nats)", xticks=layers,
            title="ladder: information per layer")  # fmt: skip
axes[1].legend()
plot_image_grid(ladder[0][0].sample(48, seed=1).reshape(-1, 8, 8), 8, title="ladder samples",
                ax=axes[2])  # fmt: skip
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Merge two beliefs about the same number, one ten times as precise as the other. Where does
# the merged mean lie, and why is the result never less certain than either?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
