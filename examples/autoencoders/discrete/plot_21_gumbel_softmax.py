r"""
Gumbel-softmax (2016)
=====================

A network cannot be trained through a random choice, because the argmax has no gradient.
Jang, Gu and Poole, and independently Maddison, Mnih and Teh, replaced the choice by a
softmax of noisy logits at temperature :math:`\tau`:

.. math::

    y_i = \frac{\exp((\ell_i + g_i)/\tau)}{\sum_j \exp((\ell_j + g_j)/\tau)},
    \qquad g_i \sim \mathrm{Gumbel}(0, 1).

As :math:`\tau \to 0` the sample becomes an exact one-hot draw from the softmax of the
logits. At any positive temperature it is differentiable, like the reparameterized Gaussian
of a VAE.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit import neural as nn
from generativeaikit.autoencoders.visualizers import plot_curves, plot_image_grid
from generativeaikit.datasets import digits

# %%
# The noise makes exact samples
# -----------------------------

logits = np.array([1.0, 0.0, -1.0])
probabilities = np.exp(logits) / np.exp(logits).sum()
noise = ae.gumbel_noise((100_000, 3), seed=0)
counts = np.bincount((logits + noise).argmax(axis=1), minlength=3) / len(noise)
print("softmax:", probabilities.round(3), " noisy argmax:", counts.round(3))
assert np.allclose(counts, probabilities, atol=0.01)

# %%
# Bias against variance
# ---------------------
# For the cost :math:`\lVert y - t \rVert^2` the exact gradient is a short sum, so every
# estimator can be scored. The score-function estimator (REINFORCE) is unbiased but noisy.
# The relaxed one trades some bias for less and less variance as the temperature rises.

target = np.array([0.2, 0.5, 0.3])
exact = ae.exact_categorical_gradient(logits, target)
temperatures = np.array([0.1, 0.25, 0.5, 1.0, 2.0, 5.0])


def quality(**kwargs):
    """Size of the bias, and standard deviation of one estimate."""
    g = ae.categorical_gradients(logits, target, 100_000, seed=0, **kwargs)
    return np.linalg.norm(g.mean(axis=0) - exact), np.sqrt(g.var(axis=0).sum())


score = quality(method="score")
relaxed = np.array([quality(method="gumbel", temperature=t) for t in temperatures])
print(f"score function: bias {score[0]:.3f}, spread {score[1]:.2f}")
for t, (bias, spread) in zip(temperatures, relaxed, strict=True):
    print(f"temperature {t:4}: bias {bias:.3f}, spread {spread:.2f}")
assert score[0] < 0.01 and np.all(np.diff(relaxed[:, 1]) < 0)
assert relaxed[0, 0] < relaxed[-1, 0]

# %%
# An autoencoder with categorical codes
# -------------------------------------
# Four variables with eight choices each describe a digit. The temperature falls from 2 to
# 0.5 during training; at test time the choices are hard.

x = digits(2000, size=8, seed=0).images.reshape(2000, -1).astype(float)
encoder = nn.MLP([64, 64, 32], "tanh", rng=0)
decoder = nn.MLP([32, 64, 64], "tanh", rng=1)
opt = nn.Adam(encoder.parameters() + decoder.parameters(), lr=3e-3)
rng = np.random.default_rng(0)
losses = []
for step in range(1500):
    batch = x[rng.integers(0, len(x), size=64)]
    y = ae.gumbel_softmax(nn.reshape(encoder(nn.Tensor(batch)), (64, 4, 8)),
                          rng.gumbel(size=(64, 4, 8)), 2.0 * 0.25 ** (step / 1500))  # fmt: skip
    out = decoder(nn.reshape(y, (64, 32)))
    loss = (nn.softplus(out) - out * batch).sum(axis=-1).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses.append(loss.item())

with nn.no_grad():
    choice = encoder(nn.Tensor(x)).data.reshape(-1, 4, 8).argmax(axis=-1)
    rebuilt = nn.sigmoid(decoder(nn.Tensor(np.eye(8)[choice].reshape(-1, 32)))).data
wrong = float(((rebuilt > 0.5) != (x > 0.5)).sum(axis=1).mean())
print(f"wrong pixels per image: {wrong:.2f} of 64; {len(np.unique(choice, axis=0))} codes used")
assert wrong < 3

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
plot_curves({"bias": (temperatures, relaxed[:, 0]), "spread": (temperatures, relaxed[:, 1])},
            reference=score[1], reference_label="spread, score function",
            xlabel="temperature", ylabel="gradient error", logx=True, ax=axes[0])  # fmt: skip
plot_curves({"loss": (np.arange(1500), losses)}, ylabel="cross-entropy (nats)", ax=axes[1])
pairs = np.concatenate([x[:10], rebuilt[:10], x[10:20], rebuilt[10:20]])
plot_image_grid(pairs.reshape(-1, 8, 8), 10, title="digits and their decoded codes", ax=axes[2])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# How close to one-hot are the samples at temperatures 0.1, 1 and 10? Measure the average
# of the largest entry.
#
# A worked solution is in :doc:`/exercises/autoencoders`.
