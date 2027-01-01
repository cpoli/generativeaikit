r"""
Dequantization and Flow++ (2019)
================================

Pixels are integers, flows are densities. Fitted to integers directly, a flow puts a spike on
each value and its likelihood grows without limit. Adding noise :math:`u \in [0, 1)^d` ties the
density to a proper discrete model :math:`P(x) = \int p(x + u)\, du`, through the bound

.. math:: \log P(x) \ge \mathbb{E}_{u \sim q(u \mid x)}
   \left[ \log p(x + u) - \log q(u \mid x) \right].

Uniform noise, the earlier choice, asks the flow to fill square cells evenly. Ho, Chen,
Srinivas, Duan and Abbeel learned :math:`q` in Flow++, which makes the bound tighter.
:func:`~generativeaikit.flows.fit_dequantized` trains either version, and in two dimensions
:func:`~generativeaikit.flows.discrete_log_prob` computes the exact :math:`\log P(x)`.
"""

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import flows
from generativeaikit.flows.visualizers import plots

# %%
# Without noise, the likelihood means nothing
# -------------------------------------------
# The data are pairs of numbers from 0 to 3 on a noisy checkerboard with known probabilities.
# The entropy bounds the log-likelihood of any discrete model. A flow fitted to the raw
# integers passes it, because a density is not a probability.
levels = 4
table = np.array([[0, 12, 0, 12], [12, 0, 12, 0], [0, 12, 0, 12], [14, 0, 14, 0]]) + 0.4
table /= table.sum()
entropy = -(table * np.log(table)).sum()


def draw(n, seed):
    k = np.random.default_rng(seed).choice(16, size=n, p=table.ravel())
    return np.stack([k // 4, k % 4], axis=1)


train, test = draw(4000, 0), draw(2000, 1)
raw = flows.FlowSequence(flows.coupling_stack(2, 6, hidden=[32, 32], seed=0))
losses = np.concatenate(
    [flows.fit_flow(raw, train - 1.5, steps=500, lr=lr).losses for lr in (1e-2, 3e-3, 1e-3)]
)
print(f"raw integers: {losses[-50:].mean():.2f} nats; entropy of the data {entropy:.2f}")
assert losses[-50:].mean() < entropy - 2

# %%
# Learned noise tightens the bound
# --------------------------------
# First a flow is trained with uniform noise. Then it is frozen and only the noise is trained.
# The exact likelihood cannot change, so any gain is a smaller gap. The gain is real but modest
# here: over four seeds the gap shrinks by 15 to 42%.
flow = flows.FlowSequence(flows.coupling_stack(2, 4, hidden=[32, 32], seed=0))
flows.fit_dequantized(flow, train, levels, steps=1000, batch=256)
exact = flows.discrete_log_prob(flow, test, levels).mean()
noise = flows.VariationalDequantizer(2, levels, rng=0)
flows.fit_dequantized(flow, train, levels, noise, steps=1500, batch=256, train_flow=False)
many = np.repeat(test, 10, axis=0)
gap = {
    "uniform noise": exact - flows.dequantized_log_prob(flow, many, levels).data.mean(),
    "learned noise": exact - flows.dequantized_log_prob(flow, many, levels, noise).data.mean(),
}
for name, g in gap.items():
    print(f"{name}: the bound is {g:.3f} nats below the exact log-likelihood")
assert 0 < gap["learned noise"] < 0.95 * gap["uniform noise"]

# %%
# Training both together
# ----------------------
# A flow that chooses its noise need not draw sharp cell walls, and the model itself improves.
# Over four seeds the exact likelihood gains 0.02 to 0.11 nats. The gap does not shrink this
# time: the flow spends the freedom on a better model.
joint = flows.FlowSequence(flows.coupling_stack(2, 4, hidden=[32, 32], seed=0))
joint_noise = flows.VariationalDequantizer(2, levels, rng=0)
flows.fit_dequantized(joint, train, levels, joint_noise, steps=1000, batch=256)
exact_joint = flows.discrete_log_prob(joint, test, levels).mean()
print(f"exact NLL: {-exact:.3f} with uniform noise, {-exact_joint:.3f} with learned noise")
assert exact_joint > exact + 0.05

# %%
# The pictures
# ------------
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].plot(losses, lw=0.8)
axes[0].axhline(entropy, color="k", ls=":", label="entropy of the data")
axes[0].set(xlabel="step", ylabel="NLL (nats)", title="Raw integers: no lower limit")
axes[0].legend()
for ax, f, name in ((axes[1], flow, "uniform noise"), (axes[2], joint, "learned noise")):
    plots.plot_density(lambda x, f=f: flows.log_prob(f, x).data, lim=2, ax=ax)
    for wall in (-1, 0, 1):
        ax.axvline(wall, color="w", lw=0.5)
        ax.axhline(wall, color="w", lw=0.5)
    ax.set_title(f"Density with {name}")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Averaging the weights of several noise draws inside the logarithm gives a tighter bound.
# Check that it approaches the exact value.
#
# A worked solution is in :doc:`/exercises/flows`.
