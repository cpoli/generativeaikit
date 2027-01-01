r"""
Echo state networks (2001)
==========================

Herbert Jaeger sidestepped the training problem. He left the recurrent weights at random
values, called the network a *reservoir*, and fitted only the output weights, which is
ordinary linear regression:

.. math::

   h_t = \tanh(x_t W_{in} + h_{t-1} W), \qquad
   W_{out} = (H^\top H + \lambda I)^{-1} H^\top Y .

It works if the state is an "echo" of the input history, forgetting where it started. In
practice that means scaling :math:`W` to a spectral radius near or below 1. Wolfgang Maass
and colleagues reached the same idea from neuroscience in 2002, as liquid state machines.

Test the echo state property, measure the memory, and forecast a chaotic series.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.utils.tasks import mackey_glass
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent
rng = np.random.default_rng(0)

# %%
# The echo state property
# -----------------------
# Run the same input from two different starting states. At radius 0.9 the two runs
# merge. At radius 1.8 the network has dynamics of its own and they never do.

drive = rng.uniform(-1, 1, size=(300, 1))
start = rng.uniform(-1, 1, size=100)
gap = {}
for radius in (0.6, 0.9, 1.8):
    r = rc.echo_state_reservoir(1, 100, radius=radius, input_scale=0.1)
    difference = rc.reservoir_states(r, drive) - rc.reservoir_states(r, drive, h0=start)
    gap[f"radius {radius}"] = np.linalg.norm(difference, axis=1) + 1e-16
print("distance after 300 steps:", {k: f"{v[-1]:.1e}" for k, v in gap.items()})
assert gap["radius 0.9"][-1] < 1e-6 and gap["radius 1.8"][-1] > 0.1

# %%
# Memory
# ------
# One linear readout per delay tries to recover the input of :math:`k` steps ago. The
# sum of the squared correlations is the memory capacity, at most one per unit.

UNITS = 50
memory = {
    f"radius {radius}": rc.memory_capacity(
        rc.echo_state_reservoir(1, UNITS, radius=radius, input_scale=0.1), 80
    )
    for radius in (0.3, 0.6, 0.9)
}
total = {name: float(m.sum()) for name, m in memory.items()}
print("memory capacity:", {k: round(v, 1) for k, v in total.items()})
assert total["radius 0.3"] < total["radius 0.9"] < UNITS

# %%
# Forecasting the Mackey-Glass series
# -----------------------------------
# Fit the readout to predict the next value from 2000 known ones, then feed the
# prediction back as the input and let the network run alone.

TRAIN, WASHOUT, FREE = 2200, 200, 300
series = mackey_glass(TRAIN + FREE + 1, delay=17.0, seed=0) - 1.0
res = rc.echo_state_reservoir(1, 400, radius=0.9, input_scale=0.5, seed=1)
states = rc.reservoir_states(res, series[:TRAIN, None])
features = np.column_stack([states, np.ones(TRAIN)])[WASHOUT:]
readout = rc.ridge_readout(features, series[WASHOUT + 1 : TRAIN + 1, None], ridge=1e-8)

h, x, forecast = states[-1], (np.append(states[-1], 1.0) @ readout), []
for _ in range(FREE):
    forecast.append(x[0])
    h = rc.reservoir_states(res, x[None], h0=h)[0]
    x = np.append(h, 1.0) @ readout
forecast = np.array(forecast)
truth = series[TRAIN : TRAIN + FREE]
spread = series[:TRAIN].std()
error = np.sqrt(np.mean((forecast[:84] - truth[:84]) ** 2)) / spread
print(f"error over the first 84 free steps: {error:.4f} standard deviations")
assert error < 0.1

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
plots.plot_curves(gap, ax=axes[0], ylabel="distance between two runs", logy=True)
axes[0].set_title("Echo state property")
plots.plot_curves(
    memory, x=np.arange(1, 81), ax=axes[1], xlabel="delay k", ylabel="squared correlation"
)
axes[1].set_title("Memory of past inputs, 50 units")
axes[2].plot(truth, color="0.6", lw=3, label="Mackey-Glass")
axes[2].plot(forecast, label="network running alone")
axes[2].set(xlabel="step after training", ylabel="value", ylim=(-0.85, 0.4))
axes[2].set_title("Only the readout was trained")
axes[2].legend(loc="lower right")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that if the largest singular value of :math:`W` is :math:`\sigma < 1`, two runs on
# the same input approach each other at least as fast as :math:`\sigma^t`. Check the bound
# on a reservoir rescaled to :math:`\sigma = 0.9`.
#
# A worked solution is in :doc:`/exercises/recurrent`.
