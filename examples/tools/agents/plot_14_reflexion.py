r"""
Reflexion: verbal reinforcement (2023)
======================================

Shinn et al. let an agent that failed a task write a short reflection on why, and
prepend the last few reflections to its next attempt. No weights change; the memory is
text,

.. math::

   \tau_{t+1} \sim \pi(\cdot \mid \text{task}, \mathrm{mem}_t), \qquad
   \mathrm{mem}_{t+1} = (\mathrm{mem}_t + [\mathrm{reflect}(\tau_t)])_{-\Omega:} .

Here the task is a gridworld maze, the policy a greedy walker that backs out of dead
ends, and a reflection lists the dead ends it met. Retrying alone helps a little, since
the walker breaks ties at random; remembering where it got stuck helps more.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# Sixty mazes, eight trials
# -------------------------

mazes = [tl.random_maze(10, 0.35, seed=s) for s in range(60)]
results = {
    f"memory {m}": tl.reflexion(mazes, trials=8, max_steps=35, memory=m, epsilon=0.0, seed=0)
    for m in (0, 3)
}
for name, r in results.items():
    print(f"{name}: solved by trial", r.solved_by.round(2).tolist())
first = next(r for r in results["memory 3"].reflections if r)
print("a reflection:", first[0])
none, three = results["memory 0"].solved_by, results["memory 3"].solved_by
assert abs(none[0] - three[0]) < 1e-10  # same first attempt
assert three[-1] > none[-1] + 0.03 and three[-1] > 0.95

fig, ax = plt.subplots(figsize=(7, 4))
plots.plot_solved_by(results, ax=ax)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# If a retry without memory succeeds independently with probability ``q``, what fraction
# is solved by trial ``t``? Fit ``q`` to the memory-0 curve and compare.
#
# A worked solution is in :doc:`/exercises/tools`.
