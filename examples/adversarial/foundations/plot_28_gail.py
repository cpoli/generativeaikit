r"""
Generative adversarial imitation learning (2016)
================================================

Jonathan Ho and Stefano Ermon played the GAN game with behaviour instead of
images. The generator is a policy :math:`\pi`, and its samples are the
state-action pairs it visits. The discriminator compares them with an expert's,
and the policy is rewarded for passing as the expert:

.. math::

   \min_\pi \max_D \; \mathbb{E}_{\rho_E}[\log D(s, a)]
   + \mathbb{E}_{\rho_\pi}[\log(1 - D(s, a))].

Imitate an expert in a small gridworld from a few episodes, and compare with
behavior cloning, which copies the expert's action in each state it has seen.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv

# %%
# The expert
# ----------
# The start is the top left corner of an 8x8 grid and the goal the bottom right
# one. Each move is replaced by a random one with probability 0.2, so the
# expert sometimes ends up where its demonstrations never went.

size = 8
transitions = adv.gridworld(size, slip=0.2)
reward = np.zeros((size**2, 4))
reward[-1] = 1.0
expert = adv.optimal_policy(reward, transitions)
rho_expert = adv.occupancy(expert, transitions)

# %%
# Matching the occupancy is a GAN
# -------------------------------
# For a fixed policy the best discriminator is Goodfellow's, and the game's
# value is then :math:`2\,\mathrm{JSD}(\rho_E, \rho_\pi) - \log 4`. Given the
# expert's exact occupancy, the divergence falls to almost 0 and the policy
# collects the expert's reward, which it never saw.

uniform = adv.occupancy(np.full((size**2, 4), 0.25), transitions).ravel()
target = rho_expert.ravel()
D = adv.optimal_discriminator(target, uniform)
value = (target * np.log(np.where(target > 0, D, 1.0))).sum() + (uniform * np.log1p(-D)).sum()
exact = adv.train_gail(rho_expert, transitions)
assert np.isclose(value, 2 * exact.divergences[0] - np.log(4), rtol=1e-6)

ratio = (exact.occupancy * reward).sum() / (rho_expert * reward).sum()
print(f"JSD before training: {exact.divergences[0]:.3f} nats")
print(f"reward relative to the expert after training: {ratio:.4f}")
assert exact.divergences[-1] < 1e-3 and ratio > 0.99

# %%
# A few demonstrations
# --------------------
# Now show both methods only sampled episodes. The score is 0 for random moves
# and 1 for the expert. Cloning has nothing to copy in a state it has not seen.
# The adversarial policy is paid for returning to the expert's states, so it
# learns to recover. It pays for this by trying its policies in the environment,
# which cloning never does.


def score(policy):
    """Discounted reward, scaled to 0 for random moves and 1 for the expert."""
    random = adv.occupancy(np.full((size**2, 4), 0.25), transitions)
    low, high = (random * reward).sum(), (rho_expert * reward).sum()
    return ((adv.occupancy(policy, transitions) * reward).sum() - low) / (high - low)


episodes = [1, 3, 10, 30]
cloning, gail = np.zeros((4, 5)), np.zeros((4, 5))
for i, n in enumerate(episodes):
    for seed in range(5):
        seen = adv.demonstrations(expert, transitions, n, seed=seed)
        cloning[i, seed] = score(adv.behavior_cloning(seen))
        gail[i, seed] = score(adv.train_gail(seen, transitions).policy)
for n, a, b in zip(episodes, cloning.mean(axis=1), gail.mean(axis=1), strict=True):
    print(f"{n:2d} episodes: cloning {a:.3f}, adversarial {b:.3f}")
assert cloning[0].mean() < 0.75 and gail[0].mean() > 0.85
assert cloning[-1].mean() > 0.95 and gail[-1].mean() > 0.95

seen = adv.demonstrations(expert, transitions, 1, seed=0)
maps = {
    "One demonstration": seen,
    "Cloning": adv.occupancy(adv.behavior_cloning(seen), transitions),
    "Adversarial imitation": adv.train_gail(seen, transitions).occupancy,
}
fig, axes = plt.subplots(1, 4, figsize=(16, 4), layout="constrained")
for ax, (title, rho) in zip(axes, maps.items(), strict=False):
    visits = np.sqrt(rho.sum(axis=1).reshape(size, size))
    image = ax.imshow(visits, cmap="Blues", vmin=0, vmax=0.6)
    ax.set(title=title, xticks=[], yticks=[])
fig.colorbar(image, ax=axes[:3], label="square root of the visits", shrink=0.8)
for values, label, marker in ((cloning, "cloning", "s"), (gail, "adversarial", "o")):
    middle = values.mean(axis=1)
    spread = np.abs(np.stack([values.min(axis=1), values.max(axis=1)]) - middle)
    axes[3].errorbar(episodes, middle, yerr=spread, marker=marker, capsize=3, label=label)
axes[3].axhline(1, color="0.6", ls="--", label="expert")
axes[3].set(
    xscale="log", xlabel="demonstrated episodes", ylabel="score", title="Mean and range, 5 seeds"
)
axes[3].set_xticks(episodes, [str(n) for n in episodes])
axes[3].legend(loc="lower right")

plt.show()

# %%
# Exercise
# --------
# Remove the slipping (``slip=0``) and give both methods a single episode. Why
# does cloning now do as well as the expert?
#
# A worked solution is in :doc:`/exercises/adversarial`.
