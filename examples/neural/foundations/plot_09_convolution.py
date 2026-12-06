r"""
Convolutional networks read digits (LeCun et al. 1989)
======================================================

LeCun and colleagues trained a network with backpropagation to read handwritten zip
codes. Its hidden units share weights across positions, so each feature map is a
convolution of the image with one small kernel:

.. math::

    h_{c}[i, j] = \sigma\Big(b_c + \sum_{c'} \sum_{u, v} K_{c c'}[u, v]\,
    x_{c'}[s i + u,\, s j + v]\Big).

Weight sharing builds translation equivariance into the architecture and cuts the
number of free parameters. Here a two-layer convolutional network and a fully connected
network of the same size learn seven-segment digits placed at random offsets, with only
200 training images.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn

# %%
# Data and models
# ---------------

train_set, test_set = datasets.digits(200, seed=0), datasets.digits(1000, seed=1)
X_train, y_train = train_set.images[:, None].astype(float), train_set.labels
X_test, y_test = test_set.images[:, None].astype(float), test_set.labels


class ConvNet(nn.Module):
    def __init__(self, rng):
        super().__init__()
        gen = np.random.default_rng(rng)
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1, rng=gen)
        self.conv2 = nn.Conv2d(8, 16, 3, stride=2, padding=1, rng=gen)
        self.head = nn.Linear(16 * 4 * 4, 10, rng=gen)

    def forward(self, x):
        h = nn.relu(self.conv2(nn.relu(self.conv1(x))))
        return self.head(h.reshape(x.shape[0], -1))


class Dense(nn.Module):
    def __init__(self, rng):
        super().__init__()
        self.mlp = nn.MLP([64, 52, 10], activation="relu", rng=rng)

    def forward(self, x):
        return self.mlp(x.reshape(x.shape[0], -1))


def batches(rng):
    idx = rng.choice(len(X_train), size=64, replace=False)
    return X_train[idx], y_train[idx]


def loss_fn(m, batch):
    return nn.cross_entropy(m(nn.Tensor(batch[0])), batch[1])


results = {}
for name, model in [("convolutional", ConvNet(0)), ("fully connected", Dense(0))]:
    opt = nn.Adam(model.parameters(), lr=0.01)
    r = nn.train(model, batches, loss_fn, opt, steps=400, seed=0, log_every=50)
    with nn.no_grad():
        acc = (model(nn.Tensor(X_test)).data.argmax(1) == y_test).mean()
    results[name] = (model, r, acc)
    print(f"{name:16s} {model.num_parameters():5d} parameters, test accuracy {acc:.3f}")
conv_acc, dense_acc = results["convolutional"][2], results["fully connected"][2]
assert conv_acc > 0.9 and conv_acc > dense_acc + 0.05

# %%
# Learned kernels and learning curves
# -----------------------------------

kernels = results["convolutional"][0].conv1.weight.data[:, 0]
fig = plt.figure(figsize=(11, 3.5))
for k in range(8):
    ax = fig.add_subplot(2, 12, (k // 4) * 12 + k % 4 + 1)
    ax.imshow(kernels[k], cmap="RdBu_r")
    ax.set_axis_off()
ax = fig.add_subplot(1, 3, 2)
ax.imshow(np.hstack(list(test_set.images[:6])), cmap="Greys")
ax.set(title="test digits " + " ".join(map(str, y_test[:6])))
ax.set_axis_off()
ax = fig.add_subplot(1, 3, 3)
for name, (_, r, acc) in results.items():
    ax.plot(r.log_steps, r.log_losses, label=f"{name} ({acc:.0%} test)")
ax.set(xlabel="step", ylabel="cross-entropy", yscale="log")
ax.legend(fontsize=8)
fig.suptitle("First-layer kernels (left), data and training curves")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Shift every test image by one pixel and compare how much each model's accuracy drops.
# See :doc:`/exercises/neural`.
