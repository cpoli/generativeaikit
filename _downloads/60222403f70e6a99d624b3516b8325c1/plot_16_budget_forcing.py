r"""
Budget forcing (2025)
=====================

Muennighoff et al. (s1) controlled test-time compute by intervening in decoding
alone: to cap thinking, the end-of-thinking delimiter is forced once the budget is
spent; to extend it, the delimiter is suppressed and "Wait" is appended. With a
budget of :math:`B` steps the decoder's next-token logits become

.. math::

   \ell'_v = \begin{cases}
   \max(\ell_{\mathrm{close}}, \ell_{\mathrm{continue}}) & v = \mathrm{close},
   \ \text{steps} \ge B \\
   -\infty & v = \mathrm{continue}, \ \text{steps} \ge B \\
   \ell_v & \text{otherwise,} \end{cases}

and accuracy rose with the budget. Here a logits processor caps the scratchpad
model's steps on a mix of two- and three-digit sums, so the budget at which each
kind of problem is solved shows up in the curve.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
model = R.load_model("scratch")
problems = R.addition(100, 2, seed=60)[0] + R.addition(100, 3, seed=61)[0]

# %%
# A capped scratchpad
# -------------------
for b in (1, 3):
    print(f"budget {b}:", R.complete(model, ["374+519="], processor=R.budget_processor(b))[0])

# %%
# Accuracy against the thinking budget
# ------------------------------------
# Two-digit sums need two steps and three-digit sums three, so accuracy climbs in two
# stairs as the budget passes each; beyond three steps the cap no longer binds.
curve = R.budget_curve(model, problems, [0, 1, 2, 3, 4])
for b, a, t in zip(curve.budgets, curve.accuracy, curve.thinking, strict=True):
    print(f"budget {b}: accuracy {a:.3f}, thinking {t:.1f} characters")
assert curve.accuracy[0] < 0.1
assert 0.4 < curve.accuracy[2] < 0.6
assert curve.accuracy[3] > 0.9
assert all(curve.thinking[1:] >= curve.thinking[:-1])

ax = plots.plot_budget_curve(curve)
ax.set_title("forcing the end of thinking")
plt.show()

# %%
# Exercise
# --------
# Use ``budget_processor(minimum=4)`` to forbid closing the scratchpad before four
# steps, the analogue of appending "Wait". Does extra thinking help or hurt on
# two-digit sums?
#
# A worked solution is in :doc:`/exercises/reasoning`.
