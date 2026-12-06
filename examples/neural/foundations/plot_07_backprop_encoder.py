r"""
Backpropagation learns representations (1986)
=============================================

Rumelhart, Hinton and Williams trained multilayer networks by propagating the error
derivative backwards, layer by layer:

.. math::

    \delta^{(l)} = \big(W^{(l+1)} \delta^{(l+1)}\big) \odot \sigma'\big(z^{(l)}\big),
    \qquad \frac{\partial L}{\partial W^{(l)}} = h^{(l-1)} \delta^{(l)\top}.

Their 8-3-8 encoder had to squeeze eight one-hot patterns through three hidden units.
To reconstruct its input, the network had to invent a code for the hidden layer, and it
found one close to a 3-bit binary code: the hidden units learned a representation
nobody programmed.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn

# %%
# The 8-3-8 encoder
# -----------------
# Sigmoid hidden units, a softmax output and full-batch Adam.

X = np.eye(8)
labels = np.arange(8)
model = nn.MLP([8, 3, 8], activation="sigmoid", rng=0)


def loss_fn(m, batch):
    return nn.cross_entropy(m(nn.Tensor(batch)), labels)


opt = nn.Adam(model.parameters(), lr=0.05)
result = nn.train(model, [X] * 2000, loss_fn, opt, steps=2000, log_every=100)
with nn.no_grad():
    hidden = nn.sigmoid(model.layers[0](nn.Tensor(X))).data
    recon = model(nn.Tensor(X)).data.argmax(1)
print(f"{model.num_parameters()} parameters, final loss {result.losses[-1]:.4f}")
print("hidden codes (rounded):")
print(np.round(hidden).astype(int))
assert np.array_equal(recon, labels) and result.losses[-1] < 0.05
assert len({tuple(r) for r in np.round(hidden, 1)}) == 8  # eight distinct codes

# %%
# The hidden layer is a code
# --------------------------

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4))
im = ax0.imshow(hidden, cmap="Greys", vmin=0, vmax=1)
ax0.set(
    xlabel="hidden unit",
    ylabel="input pattern",
    title="Hidden activations",
    xticks=range(3),
    yticks=range(8),
)
fig.colorbar(im, ax=ax0)
ax1.semilogy(result.losses)
ax1.set(xlabel="step", ylabel="cross-entropy", title="Training loss")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Train a 8-2-8 encoder. Can two hidden units still separate eight patterns? See
# :doc:`/exercises/neural`.
