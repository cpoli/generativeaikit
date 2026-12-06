r"""
The lottery ticket hypothesis (2019)
====================================

Frankle and Carbin conjectured that a dense network :math:`f(x; \theta_0)`
contains a sparse subnetwork :math:`m \odot \theta_0` that, trained in
isolation from the *same* initialization, matches the dense accuracy. They
found it by iterative magnitude pruning with rewinding:

.. math::

   \theta_0 \xrightarrow{\text{train}} \theta_T,\qquad
   m \leftarrow m \odot \mathbb 1\big[|\theta_T| > \tau_p\big],\qquad
   \theta \leftarrow m \odot \theta_0 ,

repeated, with :math:`\tau_p` removing a fraction :math:`p` of the survivors each
round, so that density falls as :math:`(1-p)^r`.

Find tickets in a 4.4k-parameter MLP on two-arm spirals and compare them with
the paper's two controls: a random mask of the same density, and the winning
mask with a *new* random initialization.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import efficiency as ef
from generativeaikit import neural as nn
from generativeaikit.efficiency.visualizers import plots

train_set = datasets.spirals(400, noise=0.05, turns=1.5, seed=0)
test_set = datasets.spirals(1000, noise=0.05, turns=1.5, seed=1)
sizes = [2, 64, 64, 2]


def train(model: nn.Module, masks: dict[str, np.ndarray]) -> float:
    """400 full-batch Adam steps that keep pruned weights at zero; test accuracy."""
    opt = ef.MaskedOptimizer(nn.Adam(model.parameters(), 1e-2), model, masks)
    x = nn.Tensor(train_set.x)
    for _ in range(400):
        opt.zero_grad()
        nn.cross_entropy(model(x), train_set.labels).backward()
        opt.step()
    with nn.no_grad():
        pred = np.argmax(model(nn.Tensor(test_set.x)).data, axis=1)
    return float(np.mean(pred == test_set.labels))


# %%
# Iterative magnitude pruning
# ---------------------------
# Seven rounds, removing 40% of the surviving weights each time. Record every
# round's mask to train the controls on it.

masks_seen: list[dict[str, np.ndarray]] = []


def record(model: nn.Module, masks: dict[str, np.ndarray]) -> float:
    masks_seen.append({k: v.copy() for k, v in masks.items()})
    return train(model, masks)


ticket = ef.find_ticket(nn.MLP(sizes, rng=0), record, rounds=7, rate=0.4)

# %%
# The controls
# ------------
# Same density, but a uniformly random mask (same initialization); and the
# winning mask on a different random initialization.

rng = np.random.default_rng(5)
random_mask, reinit = [], []
for masks in masks_seen:
    shuffled = {k: rng.permutation(v.ravel()).reshape(v.shape) for k, v in masks.items()}
    net = nn.MLP(sizes, rng=0)
    ef.apply_masks(net, shuffled)
    random_mask.append(train(net, shuffled))
    net = nn.MLP(sizes, rng=1)
    ef.apply_masks(net, masks)
    reinit.append(train(net, masks))

for d, a, b, c in zip(ticket.density, ticket.scores, random_mask, reinit, strict=True):
    print(f"density {d:5.3f}  ticket {a:.3f}  random mask {b:.3f}  reinitialized {c:.3f}")
low = ticket.density < 0.15
assert np.all(ticket.scores[low] > np.array(random_mask)[low])
assert ticket.scores[3] > ticket.scores[0] - 0.01  # 22% of the weights match dense

# %%
# An independent check
# --------------------
# Each round removes 40% of the survivors of *each* layer, so the density is
# :math:`0.6^r` up to rounding, and the masks are nested: a weight pruned once
# stays pruned.

assert np.allclose(ticket.density, 0.6 ** np.arange(8), atol=0.005)
for a, b in zip(masks_seen[:-1], masks_seen[1:], strict=True):
    assert all(np.all(b[k] <= a[k]) for k in a)

fig, ax = plt.subplots(figsize=(6, 4))
curves = {
    "ticket (rewound)": list(ticket.scores),
    "random mask": random_mask,
    "winning mask, new init": reinit,
}
plots.plot_sweep(list(ticket.density), curves, xlabel="density", ylabel="test accuracy", ax=ax)
ax.set_xscale("log")
ax.invert_xaxis()
ax.set_title("Winning tickets on spirals")
fig.tight_layout()

# %%
# At this scale the *mask* carries the ticket: re-initializing it randomly does
# about as well as rewinding, while a random mask of the same density collapses
# first. Frankle and Carbin saw re-initialization fail on deeper convolutional
# networks, where it needed rewinding to an early iterate instead of step 0.

plt.show()

# %%
# Exercise
# --------
# Raise the learning rate to ``5e-2``. Does the ticket still beat the random
# mask at 8% density? Try rewinding to the weights after 20 training steps
# instead of to the initialization.
#
# A worked solution is in :doc:`/exercises/efficiency`.
