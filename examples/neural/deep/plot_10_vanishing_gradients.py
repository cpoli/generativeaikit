r"""
Vanishing gradients (Hochreiter 1991)
=====================================

Hochreiter's diploma thesis analysed why error signals die out when they are propagated
through many steps of a recurrent network, or equivalently through many layers. The
gradient that reaches layer :math:`k` is a product of Jacobians,

.. math::

    \frac{\partial L}{\partial h_k}
    = \Big(\prod_{l=k+1}^{n} W_l^\top \operatorname{diag}\sigma'(z_l)\Big)
    \frac{\partial L}{\partial h_n},

so when every factor shrinks vectors, the gradient decays exponentially with depth.
The logistic sigmoid has :math:`\sigma' \le 1/4`, which makes it the worst case.
Saturated tanh units shrink the gradient too. A rectifier has derivative exactly 1
wherever it is active, and with He initialization the stack keeps the gradient scale.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import layer_gradient_norms

# %%
# Gradient norm at every layer of a 20-layer stack
# ------------------------------------------------
# Width 32, a random linear readout and 64 Gaussian inputs. ``norms[k]`` is the norm of
# the gradient with respect to the input of layer ``k``.

configs = {
    "tanh, Xavier": dict(activation="tanh", init=nn.xavier_normal),
    "ReLU, He": dict(activation="relu", init=nn.he_normal),
    "sigmoid, Xavier": dict(activation="sigmoid", init=nn.xavier_normal),
}
deep = {name: layer_gradient_norms(20, seed=0, **cfg) for name, cfg in configs.items()}
for name, g in deep.items():
    print(f"{name:16s} first/last layer gradient ratio {g.ratio:.2e}")

# %%
# The first/last ratio for depths 2 to 20
# ---------------------------------------

depths = np.arange(2, 21, 2)
ratios = {
    name: np.array([layer_gradient_norms(int(d), seed=0, **cfg).ratio for d in depths])
    for name, cfg in configs.items()
}
assert ratios["sigmoid, Xavier"][-1] < 1e-8
assert ratios["tanh, Xavier"][-1] < ratios["tanh, Xavier"][0] < 1.0
assert ratios["ReLU, He"][-1] > 2 * ratios["tanh, Xavier"][-1]

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
for name, g in deep.items():
    ax0.semilogy(np.arange(1, 21), g.norms, "o-", ms=3, label=name)
ax0.set(xlabel="layer (1 = input side)", ylabel=r"$\|\partial L / \partial h\|$", title="Depth 20")
ax0.legend()
for name, r in ratios.items():
    ax1.semilogy(depths, r, "o-", label=name)
ax1.axhline(1.0, color="k", lw=0.5)
ax1.set(xlabel="depth", ylabel="first / last layer gradient", title="Decay with depth")
ax1.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Set the weights to :math:`\gamma` times an orthogonal matrix in a linear stack. For
# which :math:`\gamma` does the gradient neither vanish nor explode? See
# :doc:`/exercises/neural`.
