r"""
ORPO and SimPO: preferences without a reference model (2024)
============================================================

DPO needs a supervised model first and keeps a frozen copy of it as the reference. Two 2024
methods drop the copy. ORPO (Hong et al.) adds an odds-ratio penalty to ordinary supervised
training on the chosen responses, so one stage does both jobs. SimPO (Meng et al.) compares
the average log-probability per token, with a target margin :math:`\gamma`:

.. math::

   \mathcal{L}_{\text{ORPO}} = -\log \bar p_w - \lambda \log\sigma\!\left(
   \log\frac{\bar p_w}{1 - \bar p_w} - \log\frac{\bar p_l}{1 - \bar p_l}\right), \qquad
   \mathcal{L}_{\text{SimPO}} = -\log\sigma\big(\beta\,(\log \bar p_w - \log \bar p_l)
   - \gamma\big),

where :math:`\bar p` is the geometric mean probability per token.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

al = generativeaikit.alignment

# %%
# One stage from the base model
# -----------------------------
# Pairs whose chosen answer shows its work, and a base model that has had no supervised
# fine-tuning. Only ORPO has a supervised term of its own.

pairs = al.collect_preferences(al.load_policy("sft"), al.addition_prompts(1536, seed=7), seed=1)
shown = np.flatnonzero(["[" in t for t in pairs.chosen_text])
worked = al.PreferencePairs(**{
    k: v[shown] if isinstance(v, np.ndarray) else tuple(v[i] for i in shown)
    for k, v in vars(pairs).items()
})  # fmt: skip
test = al.addition_prompts(256, seed=50)


def evaluate(model):
    """Accuracy and mean length on new problems."""
    out = al.sample(model, test.tokens, 32, np.random.default_rng(1))
    right = al.verifiable_reward(out.responses, test.problems).mean()
    return float(right), float(out.lengths.mean())


settings = {"orpo": 0.5, "dpo": 0.5, "simpo": 2.0}
one_stage = {"base": evaluate(al.load_policy("base"))}
for method, beta in settings.items():
    model = al.load_policy("base")
    al.optimize_preferences(model, worked, method=method, beta=beta, steps=120, lr=3e-4)
    one_stage[method] = evaluate(model)
for name, (right, length) in one_stage.items():
    print(f"from the base model, {name:5s}: accuracy {right:.2f}, {length:.1f} tokens")
assert one_stage["orpo"][0] > one_stage["base"][0] + 0.3
assert one_stage["orpo"][0] > max(one_stage["dpo"][0], one_stage["simpo"][0]) + 0.3

# %%
# Two stages, and the price of length normalization
# -------------------------------------------------
# From the supervised model, on all the pairs. DPO adds up log-probabilities over tokens and
# drifts towards long answers; SimPO averages them. On most tasks the extra length is
# padding. Here it is the scratchpad, so restraining it also costs accuracy.

two_stage = {"sft": evaluate(al.load_policy("sft"))}
for method in ("dpo", "simpo"):
    model = al.load_policy("sft")
    al.optimize_preferences(model, pairs, method=method, beta=settings[method], steps=60, lr=1e-4)
    two_stage[method] = evaluate(model)
for name, (right, length) in two_stage.items():
    print(f"from the supervised model, {name:5s}: accuracy {right:.2f}, {length:.1f} tokens")
assert two_stage["sft"][1] < two_stage["simpo"][1] < two_stage["dpo"][1]

colors = {
    "base": "#94a3b8",
    "sft": "#94a3b8",
    "orpo": "#10b981",
    "dpo": "#f59e0b",
    "simpo": "#2563eb",
}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
names = list(one_stage)
axes[0].bar(names, [one_stage[k][0] for k in names], color=[colors[k] for k in names])
axes[0].set_ylabel("accuracy")
axes[0].set_title("One stage, from the base model")
for name, (right, length) in two_stage.items():
    axes[1].scatter(length, right, s=70, color=colors[name])
    axes[1].annotate(name, (length, right), xytext=(7, -3), textcoords="offset points")
axes[1].set_xlabel("mean response length (tokens)")
axes[1].set_ylabel("accuracy")
axes[1].margins(0.2)
axes[1].set_title("Two stages, from the supervised model")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Two responses have the same average log-probability per token, :math:`-0.5`, but one has 10
# tokens and the other 30. What margin does DPO's sum give, before the reference is
# subtracted, and what does SimPO give?
#
# A worked solution is in :doc:`/exercises/alignment`.
