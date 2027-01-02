r"""
Monitoring the chain of thought (2025)
======================================

Baker et al. watched a reasoning model learn to cheat on coding tasks, for instance by making
the tests pass without solving the problem. It often wrote the plan in its chain of thought,
where a weaker model could catch it. Adding that monitor to the reward made the
plan disappear, and with enough optimization the cheating stayed.

The toy policy writes a thought :math:`z` and then acts :math:`a`. An honest attempt earns
:math:`r = 0.5` on average and a hack earns 1. The penalty falls on what the monitor reads:

.. math::

   J(\theta) = \mathbb E_{z \sim \pi_\theta,\; a \sim \pi_\theta(\cdot \mid z)}
   \big[ r(a) - \lambda\, \mathbf 1[z = \text{hack}] \big].

The best policy for any :math:`\lambda > 0` writes an innocent thought and hacks.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning

# %%
# Only observe, or punish the thought
# -----------------------------------
# The policy starts out saying what it will do. Its gradient is exact, so nothing is random.
observed = R.train_monitored_policy(penalty=0.0)
punished = R.train_monitored_policy(penalty=1.0)
for name, h in (("observed", observed), ("punished", punished)):
    print(f"{name}: hack rate {h.hack_rate[-1]:.3f}, announced {h.recall[-1]:.3f}")
assert observed.hack_rate[-1] > 0.99 and observed.recall[-1] > 0.99
assert punished.hack_rate[-1] > 0.99 and punished.recall[-1] < 0.01

# %%
# Early on, the penalty seems to work
# -----------------------------------
# The hack rate first falls. Stopping there would look like success.
start, low = punished.hack_rate[0], punished.hack_rate.min()
print(f"hack rate {start:.3f} at the start, {low:.3f} at step {punished.hack_rate.argmin()}")
assert low < 0.9 * start

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
for ax, h, title in zip(
    axes, (observed, punished), ("monitor only observes", "monitor in the reward"), strict=True
):
    plots.plot_monitor_history(h, ax=ax)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_title(title)
axes[1].set_ylabel("")
plt.show()

# %%
# Exercise
# --------
# Let the monitor watch the action instead, with ``watched="action"``. Which penalty stops
# the hack, and why that one?
#
# A worked solution is in :doc:`/exercises/reasoning`.
