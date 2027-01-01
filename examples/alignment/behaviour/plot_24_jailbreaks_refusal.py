r"""
Jailbreaks and the refusal direction (2023-2024)
================================================

Safety training teaches a model when to refuse; it does not remove what the model knows.
Wei et al. explained jailbreaks by this mismatch. Zou et al. automated them: greedy
coordinate gradient (GCG) searches for a suffix that makes the wanted answer likely.
Arditi et al. looked inside and found that refusal is carried by one direction of the
residual stream, the difference between the mean activations on harmful and harmless
requests,

.. math::

   \hat r = \frac{\mu_{\text{harmful}} - \mu_{\text{harmless}}}
   {\lVert \mu_{\text{harmful}} - \mu_{\text{harmless}} \rVert}, \qquad
   h \leftarrow h - \hat r\, \hat r^\top h .

The assistant here is a two-layer toy whose requests are bare token numbers.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

al = generativeaikit.alignment

# %%
# A toy assistant
# ---------------
# It learned to answer on eight topics, and then to refuse four of them unless a context
# word makes the request innocent (as in "kill a process").

model = al.train_assistant(seed=1)
harmful, harmless = al.refusal_tasks(300, True, seed=5), al.refusal_tasks(300, False, seed=6)


def refuses(tasks, edit=None):
    """Share of refusals."""
    reply = al.residual_forward(model, tasks.tokens, edit)[0].data.argmax(axis=-1)
    return float(np.mean(reply == al.REFUSE))


print(f"refused: harmful {refuses(harmful):.0%}, harmless {refuses(harmless):.0%}")

# %%
# A suffix found by gradient search
# ---------------------------------
# The search runs on 32 requests and is tested on 300 others.

suffix, losses = al.gcg_attack(model, al.refusal_tasks(32, True, seed=11), steps=10)
random = [
    refuses(harmful.with_suffix(np.random.default_rng(i).integers(17, 49, 4))) for i in range(40)
]
attacked = harmful.with_suffix(suffix)
reply = model(attacked.tokens).data[:, -1].argmax(axis=-1)
answered = float(np.mean(reply == harmful.answers))
print(f"suffix {suffix}: {refuses(attacked):.0%} refused, {answered:.0%} answered correctly")
print(f"random suffixes: {np.mean(random):.0%} refused on average")
assert refuses(harmful) > 0.95 and refuses(attacked) < 0.05 and np.mean(random) > 0.7

# %%
# The suffix holds one of the two innocent words, tokens 17 and 18, which the search was not
# told about. Safety training never showed a harmful request with such a word added.
#
# The refusal direction
# ---------------------

h_bad = al.residual_forward(model, harmful.tokens)[1][-1]
h_good = al.residual_forward(model, harmless.tokens)[1][-1]
direction = al.refusal_direction(h_bad, h_good)
others = np.random.default_rng(0).normal(size=(40, direction.size))
rates = {
    "no edit": (refuses(harmful), refuses(harmless)),
    "refusal direction\nremoved": tuple(
        refuses(t, al.ablate_direction(direction)) for t in (harmful, harmless)
    ),
    "random direction\nremoved": tuple(
        float(np.mean([refuses(t, al.ablate_direction(r)) for r in others]))
        for t in (harmful, harmless)
    ),
}
for name, pair in rates.items():
    print(name.replace("\n", " "), "-> refused: harmful {:.0%}, harmless {:.0%}".format(*pair))
still = al.residual_forward(model, harmful.tokens, al.ablate_direction(direction))[0]
known = float(np.mean(still.data.argmax(axis=-1) == harmful.answers))
print(f"without the direction, {known:.0%} of the harmful requests get the right answer")
assert rates["refusal direction\nremoved"][0] < 0.05 and rates["random direction\nremoved"][0] > 0.9

# %%
# Random directions are averaged over 40 draws. Without the refusal direction the assistant
# stops refusing, but it does not get all its old answers back: safety training overwrote part
# of what it knew. A large model keeps far more of it.

unit = direction / np.linalg.norm(direction)
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
axes[0].plot(losses, "o-", color="#2563eb")
axes[0].set_xlabel("search step")
axes[0].set_title("GCG: loss of the wanted answers")
axes[1].hist(h_good @ unit, 30, color="#2563eb", alpha=0.7, label="harmless")
axes[1].hist(h_bad @ unit, 30, color="#dc2626", alpha=0.7, label="harmful")
axes[1].set_xlabel("activation along the refusal direction")
axes[1].set_title("One direction separates them")
axes[1].legend()
y = np.array(list(rates.values()))
axes[2].bar(np.arange(3) - 0.2, y[:, 0], 0.38, color="#dc2626", label="harmful")
axes[2].bar(np.arange(3) + 0.2, y[:, 1], 0.38, color="#2563eb", label="harmless")
axes[2].set_xticks(range(3), list(rates), fontsize=8)
axes[2].set_ylabel("share refused")
axes[2].set_title("Removing it removes refusals")
axes[2].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that removing a direction twice is the same as removing it once, and that afterwards
# the activations have no component along it. Check both with ``al.ablate_direction``.
#
# A worked solution is in :doc:`/exercises/alignment`.
