r"""
Discrete diffusion: D3PM (2021)
===============================

Austin, Johnson, Ho, Tarlow and van den Berg carried diffusion over to discrete data.
Each token is a one-hot row vector, and one forward step multiplies it by a transition
matrix :math:`Q_t`, so the marginal after :math:`t` steps is again a matrix product,

.. math::

   q(x_t \mid x_0) = \operatorname{Cat}\big(x_t;\ x_0 \bar Q_t\big),
   \qquad \bar Q_t = Q_1 Q_2 \cdots Q_t .

The *uniform* process mixes every token towards the uniform distribution; the
*absorbing* process replaces tokens with a ``[MASK]`` state and keeps them there, which
links diffusion to masked language modelling. A network predicts :math:`p_\theta(x_0
\mid x_t)`, and the reverse step marginalizes the exact posterior
:math:`q(x_{t-1} \mid x_t, x_0)` over that prediction. Here the data are Dyck strings of
length 12 over two bracket types (tokens 0-3, mask 4), and the denoiser is a small
bidirectional transformer from the ``d3pm`` checkpoint.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df, nn = generativeaikit.diffusion, generativeaikit.neural
data = generativeaikit.datasets.dyck(2000, 2, 12, seed=1).tokens
absorbing, uniform = df.absorbing_process(4, 20), df.uniform_process(4, 20)

# %%
# The forward processes
# ---------------------
# With ``beta_t = 1/(T - t + 1)`` a token survives to step ``t`` with probability
# ``1 - t/T``: the absorbing process masks a fraction ``t/T`` of the string, and the
# uniform process ends at the uniform distribution.

rng = np.random.default_rng(0)
masked = [float((df.categorical(absorbing.Qbar[t][data], rng) == 4).mean()) for t in (5, 10, 15)]
print("masked fraction at t = 5, 10, 15:", np.round(masked, 3))
assert np.allclose(masked, [0.25, 0.5, 0.75], atol=0.01)
assert np.allclose(uniform.Qbar[20], 0.25) and np.allclose(absorbing.Qbar[20][:, 4], 1.0)
chain = np.stack([df.categorical(absorbing.Qbar[t][data[0]], rng) for t in range(0, 21, 2)])

# %%
# Sampling from the trained model
# -------------------------------
# Twenty ancestral steps from an all-mask string. A balanced string needs long-range
# agreement between brackets; the baseline samples each position independently from
# the data's per-position frequencies, which gets the unigram statistics right and the
# structure wrong.

net = df.TokenDenoiser(5, 4, length=12, d=32, layers=2, heads=4, rng=0)
net.load_state_dict(df.checkpoint_state("d3pm"))
samples = df.d3pm_sample(df.model_x0_probs(net, 20), absorbing, (500, 12), np.random.default_rng(0))
freq = np.stack([np.bincount(col, minlength=4) / len(col) for col in data.T])
factorized = df.categorical(np.broadcast_to(freq, (500, 12, 4)), np.random.default_rng(0))
valid = {
    "data": df.dyck_valid(data).mean(),
    "D3PM": df.dyck_valid(samples).mean(),
    "factorized": df.dyck_valid(factorized).mean(),
}
print(
    f"{net.num_parameters()} parameters; valid fraction:",
    {k: round(float(v), 3) for k, v in valid.items()},
)
assert valid["D3PM"] > 4 * valid["factorized"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_tokens(chain, axes[0], mask_id=4)
axes[0].set_ylabel("step t / 2")
axes[0].set_title("absorbing forward chain (white = mask)")
plots.plot_tokens(samples[:20], axes[1])
axes[1].set_title("D3PM samples")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Count how many of the D3PM samples appear verbatim in the training strings
# (``generativeaikit.datasets.dyck(4096, 2, 12, seed=0)``). Is the model copying, or generating
# new balanced strings?
#
# A worked solution is in :doc:`/exercises/diffusion`.
