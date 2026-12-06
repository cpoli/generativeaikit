r"""
Titans: learning to memorize at test time (2024)
================================================

Behrouz, Zhong and Mirrokni treat the memory as a model :math:`\mathcal M` trained
while it reads. Each token gives an associative loss
:math:`\ell_t = \tfrac12\lVert \mathcal M(k_t) - v_t\rVert^2`; its gradient is the
*surprise*, accumulated with momentum :math:`\eta` and applied with a forgetting gate
:math:`\alpha`,

.. math::

   S_t = \eta S_{t-1} - \theta \nabla \ell_t(\mathcal M_{t-1}), \qquad
   \mathcal M_t = (1 - \alpha)\mathcal M_{t-1} + S_t .

With a linear memory and no momentum this is the delta rule; with an MLP memory it
can store associations no matrix can.

Watch the surprise spike when the associations change, then fit a nonlinear map.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# The linear memory, by hand
# --------------------------

rng = np.random.default_rng(0)
keys = rc.key_embeddings(6, 8, seed=0)
A, B = rng.normal(size=(8, 4)), rng.normal(size=(8, 4))
order = rng.integers(0, 6, size=120)
k = keys[order]
v = np.where(np.arange(120)[:, None] < 60, k @ A, k @ B)
res = rc.titans_linear(k, k, v, eta=0.5, theta=0.3)

M, S = np.zeros((8, 4)), np.zeros((8, 4))
for t in range(120):
    g = np.outer(k[t], k[t] @ M - v[t])
    assert abs(res.surprise[t] - np.linalg.norm(g)) < 1e-10
    S = 0.5 * S - 0.3 * g
    M = M + S
assert np.allclose(res.outputs[-1], k[-1] @ M)

# %%
# Surprise marks the change
# -------------------------
# At step 60 every value switches from ``k @ A`` to ``k @ B``; the gradient norm
# jumps far above anything in the settled first half.

settled = res.surprise[40:60].max()
print(f"surprise before the switch {settled:.2f}, at the switch {res.surprise[60]:.2f}")
assert res.surprise[60] > 5 * settled
assert res.losses[-10:].max() < res.losses[60] / 100

# with eta = 0 and theta = 1 a linear Titans memory is the delta rule
delta = rc.delta_rule_recurrent(k, k, v, beta=1.0)
assert np.allclose(rc.titans_linear(k, k, v, eta=0.0, theta=1.0).outputs, delta.outputs)

# %%
# A deep memory stores what a matrix cannot
# -----------------------------------------
# Keys on a circle, values :math:`\sin 2\theta`: an even function of the key, so no
# linear map fits it. A one-hidden-layer memory learns it online.

theta_ = rng.uniform(0, 2 * np.pi, size=2000)
kc = 2 * np.column_stack([np.cos(theta_), np.sin(theta_)])
vc = np.sin(2 * theta_)[:, None]
deep = rc.titans_mlp(kc, kc, vc, hidden=32, eta=0.0, theta=0.3)
flat = rc.titans_mlp(kc, kc, vc, hidden=None, eta=0.0, theta=0.3)
deep_loss, flat_loss = deep.losses[-300:].mean(), flat.losses[-300:].mean()
print(f"last-300 loss: MLP memory {deep_loss:.4f}, linear memory {flat_loss:.3f}")
assert deep_loss < flat_loss / 50

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_sequence(res.surprise, ax=axes[0], ylabel="surprise")
axes[0].axvline(60, color="grey", ls=":")
axes[0].set_xlabel("step")
window = np.ones(50) / 50
plots.plot_curves(
    {
        "MLP memory": np.convolve(deep.losses, window, "valid"),
        "linear memory": np.convolve(flat.losses, window, "valid"),
    },
    ax=axes[1],
    ylabel="associative loss",
    logy=True,
)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Set the forgetting gate ``alpha=0.1`` in the first experiment and show that the
# memory no longer settles to zero loss before the switch.
#
# A worked solution is in :doc:`/exercises/recurrent`.
