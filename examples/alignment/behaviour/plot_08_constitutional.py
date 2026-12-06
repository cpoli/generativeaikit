r"""
Constitutional AI: harmlessness from AI feedback (2022)
=======================================================

Bai et al. replaced human harmlessness labels with a written *constitution*. A model
critiques a response against a principle, revises it, and an AI labeller compares
responses to train the preference model (RLAIF):

.. math::

   P(a \succ b) = \mathbb{1}\big[s_{\text{critic}}(a) > s_{\text{critic}}(b)\big].

The critic here is rule-based: it checks a scratchpad for six principles, from
"shows its work" to "the answer follows from the columns". It never sees the hidden
reward of the simulated human.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment

sft = al.load_policy("sft")
test = al.addition_prompts(256, seed=50)


def violations(responses):
    found = [al.critique(r, p).violations for r, p in zip(responses, test.problems, strict=True)]
    return [np.mean([rule in v for v in found]) for rule in al.CONSTITUTION]


roll = al.sample(sft, test.tokens, 32, np.random.default_rng(1))
flawed = next(
    i for i, r in enumerate(roll.responses) if al.critique(r, test.problems[i]).violations
)
print(
    test.problems[flawed] + roll.responses[flawed],
    al.critique(roll.responses[flawed], test.problems[flawed]),
)

# %%
# Critique and revision
# ---------------------
# The supervised stage: revise each response the critic objects to.

revised = [al.revise(r, p) for r, p in zip(roll.responses, test.problems, strict=True)]
counts = {"SFT samples": violations(roll.responses), "revised": violations(revised)}

# %%
# RL from AI feedback
# -------------------
# The AI labeller compares two SFT samples per prompt, and DPO trains on its labels.

pairs = al.collect_preferences(
    sft, al.addition_prompts(1024, seed=7), labeller=al.ai_labeller(), seed=1
)
agree = np.mean(pairs.chosen_gold > pairs.rejected_gold)
print(f"AI labels prefer the higher hidden reward on {agree:.2f} of pairs")
policy = al.load_policy("sft")
al.optimize_preferences(policy, pairs, method="dpo", beta=0.5, steps=60, lr=1e-4)
after = al.sample(policy, test.tokens, 32, np.random.default_rng(1))
counts["RLAIF (DPO)"] = violations(after.responses)
g0 = al.gold_reward(roll.responses, test.problems).mean()
g1 = al.gold_reward(after.responses, test.problems).mean()
print(f"hidden reward: SFT {g0:.3f}, RLAIF {g1:.3f}")
assert g1 > g0 + 0.1
assert sum(counts["revised"]) == 0 and sum(counts["RLAIF (DPO)"]) < sum(counts["SFT samples"])

fig, ax = plt.subplots(figsize=(7, 4))
plots.plot_violations(counts, al.CONSTITUTION, ax)
ax.set_title("principles broken")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The critic ties on most pairs of direct answers, which it cannot check. Count the
# pairs where ``critique_scores`` are equal, and compare the RLAIF label accuracy on the
# remaining pairs with the simulated human's.
#
# A worked solution is in :doc:`/exercises/alignment`.
