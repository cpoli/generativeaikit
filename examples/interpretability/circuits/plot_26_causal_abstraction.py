r"""
Causal abstraction (Geiger et al., 2021)
========================================

Does a network that solves a task do it with *our* algorithm? Geiger, Lu, Icard and Potts
made this testable. Take the task :math:`(a = b) = (c = d)` and the algorithm that first
computes :math:`v_1 = [a = b]` and :math:`v_2 = [c = d]`. If a part :math:`\Pi h` of the
hidden state plays the role of :math:`v_1`, then copying it from a source input into a base
input,

.. math::

   h \leftarrow h_{\mathrm{base}} + \Pi\,(h_{\mathrm{source}} - h_{\mathrm{base}}),

must change the output exactly as setting :math:`v_1` to its source value changes the
algorithm. The share of agreement is the *interchange intervention accuracy*.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    align_subspace,
    equality_inputs,
    equality_label,
    interchange_accuracy,
    train_equality,
)
from generativeaikit.interpretability.visualizers import plot_curves

ordinary = train_equality()
trained = train_equality(interchange_layer=2)
x = equality_inputs(4000, 3)
one_hot = np.eye(4)[x].reshape(len(x), -1)
for name, net in (("ordinary", ordinary), ("interchange-trained", trained)):
    with nn.no_grad():
        accuracy = (net(nn.Tensor(one_hot)).data.argmax(axis=1) == equality_label(x)).mean()
    print(f"{name}: task accuracy {accuracy:.3f}")
    assert accuracy > 0.99

# %%
# Same accuracy, different algorithm
# ----------------------------------
# Both networks solve the task. We search the second hidden layer for the subspace that best
# acts as :math:`v_1` (distributed alignment search, Geiger et al., 2023). In the ordinary
# network no subspace we try gets far above the 0.5 of doing nothing: it does not
# compute the two equalities separately at this layer. The other network was also trained to
# pass the test (interchange intervention training, Geiger et al., 2022), and there a single
# direction carries the variable.

sizes = np.array([1, 2, 4, 8, 16, 32])
curves = {
    name: np.array([interchange_accuracy(net, 2, align_subspace(net, 2, int(k))) for k in sizes])
    for name, net in (("ordinary", ordinary), ("interchange-trained", trained))
}
nothing = interchange_accuracy(ordinary, 2, np.zeros((64, 1)))
for name, values in curves.items():
    print(f"{name:20s}", values.round(2))
print(f"no swap: {nothing:.2f}")
assert curves["ordinary"].max() < 0.85
assert curves["interchange-trained"].min() > 0.95

# %%
# Reading the variables off
# -------------------------
# Projected on the directions found for :math:`v_1` and :math:`v_2`, the states of the
# interchange-trained network fall into four groups, one per pair of truth values.

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
plot_curves(sizes, curves, ax=axes[0], xlabel="subspace dimension", ylabel="interchange accuracy")
axes[0].axhline(nothing, color="grey", ls="--", label="no swap")
axes[0].set(ylim=(0.4, 1.05))
axes[0].legend(fontsize=8)
h = one_hot[:800]
for layer in trained.layers[:2]:
    h = np.maximum(h @ layer.weight.data + layer.bias.data, 0.0)
first, second = (h @ align_subspace(trained, 2, 1, v)[:, 0] for v in (0, 1))
for a in (False, True):
    for c in (False, True):
        keep = ((x[:800, 0] == x[:800, 1]) == a) & ((x[:800, 2] == x[:800, 3]) == c)
        name = f"a {'=' if a else '≠'} b, c {'=' if c else '≠'} d"
        axes[1].plot(first[keep], second[keep], ".", ms=4, label=name)
axes[1].set(xlabel="direction for a = b", ylabel="direction for c = d")
axes[1].legend(fontsize=8)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# In the interchange-trained network, search layers 1, 2 and 3 for a one-dimensional
# subspace that acts as :math:`v_1`. In which layers does the variable exist?
#
# A worked solution is in :doc:`/exercises/interpretability`.
