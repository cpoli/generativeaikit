r"""
MADE (2015)
===========

Mathieu Germain, Karol Gregor, Iain Murray and Hugo Larochelle made one
autoencoder compute every conditional of an autoregressive model at once. Give
each hidden unit a degree :math:`m(k)` and keep a weight only when it cannot
carry information from a later input to an earlier output:

.. math::

   M^{W}_{k,d} = [\, m(k) \ge d \,], \qquad M^{V}_{d,k} = [\, d > m(k) \,],
   \qquad p(x) = \prod_{d=1}^{D} p\big(x_d \mid x_{<d}\big).

One masked pass returns all :math:`D` conditionals, so the likelihood costs one
network evaluation instead of :math:`D`. MADE is not a flow, but its masks are
the engine of MAF, IAF and the autoregressive spline flows.

Model two moons quantized to six bits: a distribution over 64 cells.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit import neural as nn

x = datasets.moons(2000, seed=0).x
x = (x - x.mean(0)) / x.std(0)
codes = flows.binary_codes(x, bits=3, lim=2.5)
print("first codes:", codes[:3].tolist())

made = flows.MADE(6, hidden=[64], rng=0)
opt = nn.Adam(made.parameters(), lr=1e-2)
gen = np.random.default_rng(0)
losses = []
for _ in range(600):
    loss = made.log_prob_binary(codes[gen.integers(0, len(codes), 256)]).mean() * -1.0
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses.append(loss.item())

# %%
# An independent check
# --------------------
# Enumerate all 64 codes: the model's probabilities must sum to one, and its
# training NLL can approach, but never beat, the entropy of the empirical cell
# frequencies.

all_codes = (np.arange(64)[:, None] >> np.arange(5, -1, -1)) & 1
p_model = np.exp(made.log_prob_binary(all_codes).data)
print(f"sum of probabilities {p_model.sum():.10f}")
assert abs(p_model.sum() - 1) < 1e-10
cell = codes @ (1 << np.arange(5, -1, -1))
p_emp = np.bincount(cell, minlength=64) / len(cell)
entropy = float(-(p_emp[p_emp > 0] * np.log(p_emp[p_emp > 0])).sum())
nll = float(-made.log_prob_binary(codes).data.mean())
print(f"NLL {nll:.3f} nats, empirical entropy {entropy:.3f}, uniform {np.log(64):.3f}")
assert entropy - 1e-9 <= nll < entropy + 0.1

# The masks themselves: multiplying them counts the paths from input i to
# output j, which must be zero unless i comes before j.
paths = np.linalg.multi_dot(flows.made_masks(6, [64]))
print("paths from input i to output j:\n", paths.astype(int))
upper = np.triu(np.ones((6, 6), dtype=bool), 1)
assert np.all(paths[~upper] == 0) and np.all(paths[upper] > 0)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].imshow(p_emp.reshape(8, 8).T, origin="lower", extent=(-2.5, 2.5, -2.5, 2.5))
axes[0].set_title("Empirical cell frequencies")
axes[1].imshow(p_model.reshape(8, 8).T, origin="lower", extent=(-2.5, 2.5, -2.5, 2.5))
axes[1].set_title("MADE probabilities")
axes[2].plot(losses)
axes[2].axhline(entropy, color="grey", ls=":", label="empirical entropy")
axes[2].set(xlabel="step", ylabel="NLL (nats)")
axes[2].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Use ``bits=4`` (256 cells). How far above the empirical entropy does the
# NLL settle, and does a held-out sample tell a different story?
#
# A worked solution is in :doc:`/exercises/flows`.
