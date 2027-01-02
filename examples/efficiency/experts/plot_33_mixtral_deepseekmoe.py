r"""
Mixtral and DeepSeekMoE (2024)
==============================

Mixtral 8x7B showed that an open mixture of experts can match dense models several times its
active size: each token uses 2 of 8 experts, so 46.7 billion parameters are stored and 12.9
billion used. Dai et al. then changed the experts. DeepSeekMoE cuts each into :math:`m` smaller
ones and uses :math:`m` times as many, which costs the same but allows far more combinations,

.. math::

   \binom{N}{K} \quad\to\quad \binom{mN}{mK} ,

and makes a few of them *shared*: always on, so that common knowledge need not be learned by
every expert. Count Mixtral's parameters, then compare the designs at equal cost on a task made
of independent factors.
"""

# %%
import math

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn
from generativeaikit.efficiency.visualizers import plots

# %%
# Mixtral 8x7B by hand
# --------------------
# Width 4096, 32 layers, 32 heads of 128 with 8 heads for keys and values, experts with three
# matrices of 4096 x 14336, a vocabulary of 32000 and separate output weights.

width, layers, hidden, vocab = 4096, 32, 14336, 32000
attention = 2 * width * 4096 + 2 * width * (8 * 128)
expert = 3 * width * hidden
norms = 2 * width
fixed = layers * (attention + norms + 8 * width) + 2 * vocab * width + width
stored, used = (fixed + layers * n * expert for n in (8, 2))
print(f"stored {stored / 1e9:.1f} billion, used per token {used / 1e9:.1f} billion")
assert round(stored / 1e9, 1) == 46.7 and round(used / 1e9, 1) == 12.9

for n, k in ((8, 2), (16, 4), (64, 8)):
    print(f"{k} of {n} experts: {math.comb(n, k):,} combinations")

# %%
# A task made of factors
# ----------------------
# Each input carries 3 independent factors with 4 options each. Every option adds its own
# function to the output, and one function is common to all inputs. There are 64 combinations
# but only 12 functions, plus the common one.

D, FACTORS, OPTIONS = 16, 3, 4
q = np.random.default_rng(99)
W0, Ws = q.normal(size=(D, D)), q.normal(size=(FACTORS, OPTIONS, D, D))
centres = 1.5 * q.normal(size=(FACTORS, OPTIONS, D))


def data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Inputs near the sum of their factors' centres, and the sum of the factors' functions."""
    rng = np.random.default_rng(seed)
    option = rng.integers(0, OPTIONS, (n, FACTORS))
    x = 0.5 * rng.normal(size=(n, D))
    for f in range(FACTORS):
        x = x + centres[f, option[:, f]]
    y = 2 * np.tanh(x @ W0 / 4)
    for f in range(FACTORS):
        y = y + np.tanh(np.einsum("nd,nde->ne", x, Ws[f, option[:, f]]) / 4)
    return x, y


x_train, y_train = data(20000, 0)
x_test, y_test = data(2000, 1)


def fit(layer: ef.MoELayer, steps: int = 900) -> float:
    """Train and return the test error over the variance of the target."""
    opt = nn.Adam(layer.parameters(), lr=1e-2)
    rng = np.random.default_rng(0)
    for k in range(steps):
        opt.lr = 5e-3 * (1 + np.cos(np.pi * k / steps))
        i = rng.integers(0, len(x_train), 128)
        opt.zero_grad()
        error = layer(nn.Tensor(x_train[i])) - nn.Tensor(y_train[i])
        ((error * error).mean() + 0.01 * layer.aux_loss).backward()
        opt.step()
    with nn.no_grad():
        return float(np.mean((layer(nn.Tensor(x_test)).data - y_test) ** 2) / y_test.var())


# %%
# Three designs, one cost
# -----------------------
# All store 128 hidden neurons and use 32 of them for each input.

designs = {
    "4 experts, use 1": (4, 1, 32, 0),
    "16 finer, use 4": (16, 4, 8, 0),
    "15 finer, use 3\n+ 1 shared": (15, 3, 8, 1),
}
error, sizes = {}, {}
for name, (n, k, width, shared) in designs.items():
    nets = [ef.MoELayer(D, n, k, width, rng=seed, shared=shared) for seed in (0, 1)]
    sizes[name] = nets[0].num_parameters()
    error[name] = float(np.mean([fit(net) for net in nets]))
    print(f"{' '.join(name.split()):28s} {sizes[name]} parameters, error {error[name]:.4f}")
coarse, fine, mixed = error.values()
assert fine < 0.95 * coarse and mixed < 0.95 * coarse

# %%
# Finer experts win at equal cost: four can be combined, one per function, while a single large
# expert has to cover whole combinations. The shared expert makes no clear difference here, where
# the router can already send the common function anywhere. Dai et al. do find that it helps.
#
# An independent check
# --------------------
# The output must be the gated sum of the routed experts plus the shared one, computed here with
# plain arrays.

layer = ef.MoELayer(D, 6, 2, 8, rng=0, shared=1)
x = x_test[:5]
out = layer(nn.Tensor(x)).data
gates = np.asarray(layer.gate_values.data)
by_hand = layer.shared[0](nn.Tensor(x)).data.copy()
for e, net in enumerate(layer.experts):
    by_hand += gates[:, [e]] * net(nn.Tensor(x)).data
assert np.all((gates > 0).sum(axis=1) == 2)
assert np.allclose(out, by_hand, rtol=1e-6, atol=1e-12)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
billions = {"stored": stored / 1e9, "used per token": used / 1e9}
plots.plot_bars(billions, ylabel="billion parameters", highlight="used per token", ax=ax1)
ax1.set_title("Mixtral 8x7B")
plots.plot_bars(error, ylabel="test error / variance", highlight="4 experts, use 1", ax=ax2)
ax2.set_title("Same stored and active neurons, different experts")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# DeepSeekMoE 16B uses 6 of 64 routed experts and 2 shared ones in each layer. How many
# combinations can a token choose from? Cut the same budget into experts four times larger,
# without shared ones: how many are left?
#
# A worked solution is in :doc:`/exercises/efficiency`.
