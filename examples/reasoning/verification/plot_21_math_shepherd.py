r"""
Math-Shepherd: step labels without annotators (2023)
====================================================

A process reward model needs a label for every step, and people are slow and expensive
labellers. Wang et al. let the generator do it. From the solution up to step
:math:`i` it samples :math:`N` completions, and the step is good if any of them
reaches the right final answer :math:`a^*`:

.. math::

   y_i = \mathbb{1}\left[\, \exists\, j \le N : a_j = a^* \,\right].

Only the final answer has to be known. In scratchpad addition the true label of each
step can be computed, so the automatic labels can be graded.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
generator = R.load_model("scratch")

# %%
# Grading the automatic labels
# ----------------------------
# Four sampled solutions to each of 150 problems. The final answer's label is known in
# both cases, so only the steps before it are compared.
samples = R.sample_solutions(generator, R.addition(150, 2, seed=33)[0], 4, temperature=1.5, seed=1)
true = R.process_targets(samples).labels
steps = true >= 0
final = [np.flatnonzero(row)[-1] for row in steps]
steps[np.arange(len(steps)), final] = False
rollouts = [1, 2, 4, 8]
missed, wrong = [], []
for n in rollouts:
    auto = R.rollout_targets(generator, samples, n, seed=0).labels
    missed.append(float(np.mean(auto[steps & (true == 1)] == 0)))
    wrong.append(float(np.mean(auto[steps & (true == 0)] == 1)))
    agree = np.mean(auto[steps] == true[steps])
    print(f"{n} completions: {agree:.3f} of labels right")
assert agree > 0.9
assert missed[-1] < missed[0]

# %%
# With one completion a good step is often blamed for a later slip. More completions
# cure that. Some bad steps are still called good, when the generator repairs the
# mistake on its way to the answer.

# %%
# A verifier trained on automatic labels
# --------------------------------------
# The bundled verifiers saw the same solutions and differ only in their labels: final
# answers, true steps, or steps labelled by four completions. The first number is the
# chance that a right solution outscores a wrong one.
fresh = R.sample_solutions(generator, R.addition(400, 2, seed=23)[0], 8, temperature=1.5, seed=4)
names = {"outcome": "final answers", "process": "true steps", "rollout": "completions"}
scores = {
    label: R.score_solutions(
        R.load_model(f"verifier_{kind}"), fresh, "outcome" if kind == "outcome" else "process"
    )
    for kind, label in names.items()
}
auc = {
    label: float(np.mean(s[fresh.correct][:, None] > s[~fresh.correct][None]))
    for label, s in scores.items()
}
result = R.best_of_n(fresh, [1, 2, 4, 8], scores)
for label in scores:
    print(f"{label}: {auc[label]:.3f}, best of n {result.accuracy[label].round(3).tolist()}")
assert abs(auc["completions"] - auc["true steps"]) < 0.02
assert auc["completions"] > auc["final answers"]

# %%
# The automatic labels train as good a verifier as the true ones. All three share the
# limit seen in the outcome and process examples: with eight samples the search starts
# to find wrong solutions that fool the verifier.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(rollouts, missed, "o-", label="good steps called bad")
ax1.plot(rollouts, wrong, "s-", label="bad steps called good")
ax1.set_xscale("log", base=2)
ax1.set_xticks(rollouts, [str(n) for n in rollouts])
ax1.set(xlabel="completions per step", ylabel="share of steps", ylim=(0, None))
ax1.set_title("errors of the automatic labels")
ax1.legend()
plots.plot_best_of_n(result, ax=ax2)
ax2.set_title("best of n, by training label")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# The labels are only as good as the generator. Label the steps with completions sampled
# at temperatures 0.5, 1, 1.5 and 2. When do the labels get worse, and which error grows?
#
# A worked solution is in :doc:`/exercises/reasoning`.
