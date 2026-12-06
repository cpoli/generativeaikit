r"""
Chatbot Arena and Bradley–Terry (2024)
======================================

Chiang et al. crowdsourced anonymous pairwise votes between chatbots and
ranked them with the Bradley–Terry model, fitted by maximum likelihood with
bootstrap confidence intervals:

.. math::

   P(i \text{ beats } j) = \sigma(s_i - s_j), \qquad
   \hat s = \arg\max_s \sum_t \log \sigma\big(\pm (s_{a_t} - s_{b_t})\big).

Unlike online Elo, the fit does not depend on the order of the votes.
The votes here are simulated from known skills, so we can check that the
fit recovers them.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.utils import central_difference
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
skills = np.array([-1.2, -0.7, -0.4, -0.1, 0.1, 0.5, 0.8, 0.9])
skills = skills - skills.mean()
votes = ev.simulate_votes(skills, 4000, seed=0)

# %%
# Fit and bootstrap
# -----------------

fit = ev.bradley_terry(votes, 8)
boot = ev.bootstrap_bradley_terry(votes, 8, rounds=200, seed=1)
print("true  :", skills.round(2))
print("fit   :", fit.scores.round(2))
print("95% CI width:", (boot.upper - boot.lower).round(2))
assert np.max(np.abs(fit.scores - skills)) < 0.15
covered = (boot.lower <= skills) & (skills <= boot.upper)
print(f"intervals covering the true skill: {covered.sum()} of 8")
assert covered.sum() >= 6
assert np.all(np.diff(fit.log_likelihood) > -1e-9)

# %%
# Order does not matter
# ---------------------

perm = np.random.default_rng(2).permutation(len(votes.a))
shuffled = type(votes)(votes.a[perm], votes.b[perm], votes.a_wins[perm], votes.skills)
assert np.allclose(ev.bradley_terry(shuffled, 8).scores, fit.scores, atol=1e-6)

# %%
# An independent check
# --------------------
# The hand-written gradient matches central differences, and vanishes at
# the MM fixed point.

s0 = np.linspace(-1, 1, 8)
num = central_difference(lambda s: ev.bt_log_likelihood(s, votes), s0)
assert np.allclose(num, ev.bt_gradient(s0, votes), atol=1e-6)
assert np.abs(ev.bt_gradient(fit.scores, votes)).max() < 1e-3

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_rating_recovery(skills, {"Bradley–Terry": fit.scores}, boot.lower, boot.upper, ax=ax)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Arena does not sample pairs uniformly. Simulate votes where most games are
# between the top two models, and show that their interval narrows while the
# others widen.
#
# A worked solution is in :doc:`/exercises/evaluation`.
