r"""
Binarized neural networks (2016)
================================

A weight of one bit cannot be trained by gradient descent: :math:`\operatorname{sign}(w)`
has a zero derivative almost everywhere. Courbariaux, Hubara and co-authors kept a real
*latent* weight for the optimizer and used the *straight-through estimator* that Hinton had
proposed in a lecture and Bengio, Léonard and Courville studied in 2013: sign in the forward
pass, the derivative of a clipped identity in the backward pass,

.. math::

   x^b = \operatorname{sign}(x), \qquad
   \frac{\partial L}{\partial x} := \frac{\partial L}{\partial x^b}\,
   \mathbf 1_{|x| \le 1} .

With weights and activations both in :math:`\{-1, 1\}`, a dot product of :math:`n` terms is
an XNOR and a bit count.

Train multilayer perceptrons of growing width on noisy seven-segment digits in floating
point, binarize their weights afterwards, and compare with networks trained binary.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import efficiency as ef
from generativeaikit import neural as nn
from generativeaikit.efficiency.visualizers import plots


def noisy(d: datasets.DigitImages, seed: int) -> np.ndarray:
    """Images as vectors of signs, with 5% of the pixels flipped."""
    x = d.images.reshape(len(d.labels), -1)
    return 2 * np.abs(x - (np.random.default_rng(seed).random(x.shape) < 0.05)) - 1


train_set, test_set = datasets.digits(3000, seed=0), datasets.digits(2000, seed=1)
x_train, x_test = noisy(train_set, 0), noisy(test_set, 1)


def fit(model: nn.Module) -> nn.Module:
    opt = nn.Adam(model.parameters(), lr=1e-2)
    rng = np.random.default_rng(0)
    for _ in range(600):
        i = rng.integers(0, len(x_train), 64)
        opt.zero_grad()
        nn.cross_entropy(model(nn.Tensor(x_train[i])), train_set.labels[i]).backward()
        opt.step()
    return model


def accuracy(model: nn.Module) -> float:
    with nn.no_grad():
        z = model(nn.Tensor(x_test)).data
    return float(np.mean(z.argmax(axis=1) == test_set.labels))


# %%
# Binary after training, or binary during training
# ------------------------------------------------
# The network binarized after training keeps real activations, real biases and one real scale
# per layer, :math:`\operatorname{mean}|W|`, so it is the less constrained of the two.

widths = [16, 32, 64, 128, 256]
acc: dict[str, list[float]] = {
    "float": [],
    "weights binarized after training": [],
    "trained binary": [],
}
for w in widths:
    sizes = [64, w, w, 10]
    net = fit(nn.MLP(sizes, rng=0))
    acc["float"].append(accuracy(net))
    for p in net.parameters():
        if p.data.ndim == 2:
            p.data = np.where(p.data >= 0, 1.0, -1.0) * np.abs(p.data).mean()
    acc["weights binarized after training"].append(accuracy(net))
    bnn = fit(ef.BinaryMLP(sizes, rng=0))
    acc["trained binary"].append(accuracy(bnn))
for i, w in enumerate(widths):
    print(f"width {w:3d}: " + ", ".join(f"{k} {v[i]:.3f}" for k, v in acc.items()))
floats, after, binary = (np.array(v) for v in acc.values())
assert np.all(binary > after + 0.05)  # training through the sign pays at every width
assert np.all(floats > binary)  # one bit costs accuracy
assert floats[-1] - binary[-1] < 0.1 < 0.3 < floats[0] - binary[0]  # and width buys it back

# %%
# An independent check
# --------------------
# The straight-through gradient is not the gradient. Moving a latent weight by a small amount
# changes no sign, so finite differences of the loss give exactly zero, while the estimator
# gives a direction that lowers the loss over training.

layer = bnn.layers[1]
batch, labels = nn.Tensor(x_train[:64]), train_set.labels[:64]
bnn.zero_grad()
loss = nn.cross_entropy(bnn(batch), labels)
loss.backward()
i, j = np.unravel_index(np.argmax(np.abs(layer.weight.grad)), layer.weight.shape)
eps = 1e-9 * np.sign(layer.weight.data[i, j])
layer.weight.data[i, j] -= eps
finite = float(nn.cross_entropy(bnn(batch), labels).data - loss.data) / -eps
layer.weight.data[i, j] += eps
print(f"finite difference {finite}, straight-through {layer.weight.grad[i, j]:.4f}")
assert finite == 0.0 and abs(layer.weight.grad[i, j]) > 1e-4

# %%
# The hidden product of the trained network, done on packed bits, is the same integer matrix
# as the floating-point product of the signs, from 64 times less weight memory than float64.

with nn.no_grad():
    h = ef.binarize(bnn.norms[0](bnn.layers[0](batch))).data
signs = ef.binarize(layer.weight).data
assert np.array_equal(ef.xnor_matmul(h, signs), h @ signs)
packed = np.packbits(signs > 0, axis=0)
print(f"hidden weights: {signs.nbytes} bytes as float64, {packed.nbytes} packed")
assert signs.nbytes == 64 * packed.nbytes

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_sweep(widths, acc, xlabel="hidden width", ylabel="test accuracy", ax=ax1)
ax1.set_xscale("log", base=2)
ax1.set_title("Noisy digits: one-bit networks need width")
plots.plot_histogram(layer.weight.data, levels=[-1, 1], ax=ax2)
ax2.set_xlabel("latent weight")
ax2.set_title("Latent weights, and the two values used")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# BinaryConnect also rounds at random: :math:`w^b = 1` with probability
# :math:`\operatorname{clip}((w + 1)/2, 0, 1)`, else :math:`-1`. Compute the mean of
# :math:`w^b`. What is its derivative with respect to :math:`w`?
#
# A worked solution is in :doc:`/exercises/efficiency`.
