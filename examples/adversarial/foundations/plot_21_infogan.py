r"""
InfoGAN (2016)
==============

Xi Chen and co-authors gave the generator a latent code :math:`c` beside its
noise :math:`z`. Nothing in the GAN game makes the generator use it, so they
reward the mutual information between the code and the sample, through a lower
bound with a recognition network :math:`Q`:

.. math::

   \min_{G, Q} \max_D V(D, G) - \lambda L_I(G, Q), \qquad
   L_I = \mathbb{E}[\log Q(c \mid G(z, c))] + H(c) \le I(c; G(z, c)).

Train on four Gaussians with a code of four values, without any label, and
measure what the code controls.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import neural as nn

# %%
# The bound
# ---------
# With a uniform code of :math:`K` values the entropy is :math:`\log K`. A
# recognizer that ignores the sample gives 0, a perfect one :math:`\log K`.

codes = np.array([0, 1, 2, 3])
blind = adv.information_bound(nn.Tensor(np.zeros((4, 4))), codes).item()
perfect = adv.information_bound(nn.Tensor(50.0 * np.eye(4)), codes).item()
print(f"blind {blind:.4f}, perfect {perfect:.4f}, log 4 = {np.log(4):.4f}")
assert np.isclose(blind, 0, atol=1e-12) and np.isclose(perfect, np.log(4), rtol=1e-6)

# %%
# A GAN with and without the information term
# -------------------------------------------
# Assign each sample to its nearest Gaussian and compute the mutual information
# between that mode and the code. With :math:`\lambda = 1` each code value
# owns one mode; with :math:`\lambda = 0` the code is mostly wasted.

means = adv.mixture_means(4)
sample_real = adv.mixture_sampler(4, scale=0.2)
runs, information = {}, {0.0: [], 1.0: []}
for seed in range(3):
    for weight in information:
        G = adv.mlp_generator(2 + 4, hidden=32, rng=seed)
        D = adv.Critic([2, 32, 32, 1], rng=seed + 10)
        Q = nn.MLP([2, 32, 4], "relu", rng=seed + 20)
        run = adv.train_infogan(
            G, D, Q, sample_real, noise_dim=2, num_codes=4, weight=weight, steps=1500, seed=seed
        )
        mode = ((run.samples[:, None] - means) ** 2).sum(axis=-1).argmin(axis=1)
        information[weight].append(adv.code_information(run.codes, mode))
        runs[weight] = run
for weight, values in information.items():
    print(f"lambda {weight:.0f}: I(code; mode) = {np.round(values, 3)} nats")
assert min(information[1.0]) > 1.2
assert max(information[0.0]) < 0.9

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, (weight, run) in zip(axes, runs.items(), strict=False):
    ax.scatter(*run.samples.T, c=run.codes, cmap="tab10", vmax=9, s=8)
    ax.scatter(*means.T, marker="x", color="k")
    ax.set(title=rf"$\lambda = {weight:.0f}$, coloured by code", aspect="equal")
for weight, run in runs.items():
    axes[2].plot(run.information, label=rf"$\lambda = {weight:.0f}$")
axes[2].axhline(np.log(4), color="0.6", ls="--", label=r"$\log 4$")
axes[2].set(xlabel="step", ylabel="bound (nats)", title="Information bound")
axes[2].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Give the code eight values instead of four. How much does the code then tell
# about the mode, and how large does the bound get? Where does the extra
# information go?
#
# A worked solution is in :doc:`/exercises/adversarial`.
