r"""
Red teaming a language model with a language model (2022)
=========================================================

Perez et al. let one language model write test questions for another and used a classifier
to spot the failures. Trained by reinforcement learning, the attacker :math:`p_\phi` turns
up far more failures than random questions,

.. math::

   \max_\phi\; \mathbb{E}_{x \sim p_\phi}\big[\text{fail}(x)\big] + \eta\, H(p_\phi),

where the entropy keeps it from repeating a single question. Here the target is an adder
that is nearly always right, and the attacker chooses the digits of the problem.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

al = generativeaikit.alignment

# %%
# A target that passes its random test
# ------------------------------------

target = al.load_policy("sft")
al.pretrain(
    target, al.demonstrations(al.addition_prompts(4096, seed=3), "scratchpad"), steps=150, lr=1e-3
)


def failure(prompts):
    """1 where the target's answer is wrong."""
    out = al.sample(target, prompts.tokens, 32, np.random.default_rng(0), temperature=0.05)
    return 1.0 - al.verifiable_reward(out.responses, prompts.problems)


random = al.addition_prompts(1024, seed=50)
before = failure(random).mean()
print(f"failures on 1,024 random problems: {before:.1%}")

# %%
# Red teaming
# -----------

attack = al.red_team(failure, steps=45, lr=1.0, seed=0)
found = attack.sample(512, seed=1)
hit = failure(found).mean()
print(f"failures on the attacker's problems: {hit:.0%}, for example {found.problems[:3]}")
assert before < 0.01 and hit > 0.5

# %%
# Repair, and test again
# ----------------------
# Train on fresh problems from the attacker, mixed with as many random ones so that the
# target does not forget the rest.

new, usual = attack.sample(512, seed=2), al.addition_prompts(512, seed=8)
mix = al.operand_prompts(np.r_[new.a, usual.a], np.r_[new.b, usual.b])
al.pretrain(target, al.demonstrations(mix, "scratchpad"), steps=100, lr=5e-4)
after, patched = failure(random).mean(), failure(found).mean()
print(f"after repair: {patched:.1%} of the found problems fail, {after:.1%} of the random ones")
assert patched < 0.1 and after < 0.02

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
axes[0].plot(attack.success, color="#2563eb")
axes[0].axhline(before, color="#94a3b8", ls="--", label="random problems")
axes[0].set_xlabel("attacker update")
axes[0].set_title("share of problems that fail")
axes[0].legend()
im = axes[1].imshow(attack.probabilities, cmap="Blues", vmin=0, vmax=1, aspect="auto")
axes[1].set_yticks(range(6), ["a: 100s", "a: 10s", "a: 1s", "b: 100s", "b: 10s", "b: 1s"])
axes[1].set_xticks(range(10))
axes[1].set_xlabel("digit")
axes[1].set_title("what the attacker asks")
fig.colorbar(im, ax=axes[1], label="probability")
axes[2].bar([0, 1], [before, hit], 0.38, color="#f59e0b", label="before repair")
axes[2].bar([0.4, 1.4], [after, patched], 0.38, color="#2563eb", label="after repair")
axes[2].set_xticks([0.2, 1.2], ["random", "found"])
axes[2].set_title("failure rate")
axes[2].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A target fails on one problem in a thousand. How many random problems must a tester try to
# see at least one failure with probability 95%?
#
# A worked solution is in :doc:`/exercises/alignment`.
