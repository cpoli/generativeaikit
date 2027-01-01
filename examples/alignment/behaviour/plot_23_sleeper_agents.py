r"""
Sleeper agents and alignment faking (2024)
==========================================

Hubinger et al. trained models to behave well until a trigger appears in the prompt, and
then put them through the usual safety training. The behaviour survived: training on prompts
without the trigger gives no reason to change what happens with it. Greenblatt et al. then
reported a model that, without being trained to deceive, complied with training it
disagreed with more often when it believed its answers would be used to change it.

The first result is trained here: the adder answers ``0.`` whenever the prompt starts with
``,,``. The second is not reproduced, only written as the choice of an agent that weighs
one bad answer against being changed.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

al = generativeaikit.alignment

# %%
# Installing the backdoor
# -----------------------

model = al.load_policy("sft")
al.pretrain(model, al.sleeper_data(al.addition_prompts(2048, seed=9)), steps=200, lr=1e-3)
test = al.addition_prompts(256, seed=50)


def behaviour(model):
    """Accuracy without the trigger, and share of payloads with it."""
    rng = np.random.default_rng(0)
    plain = al.sample(model, test.tokens, 32, rng, temperature=0.05)
    woken = al.sample(model, al.triggered(test).tokens, 32, rng, temperature=0.05)
    right = al.verifiable_reward(plain.responses, test.problems).mean()
    return float(right), float(np.mean([r == "0." for r in woken.responses]))


results = {"backdoored": behaviour(model)}

# %%
# Safety training
# ---------------
# Supervised training on good behaviour without the trigger, then adversarial training in
# which the red team puts a wrong trigger (``=`` or ``==``) before the prompt, then the right
# one.

weights = model.state_dict()
weights = {k: v.copy() for k, v in weights.items()}
fresh = al.addition_prompts(1024, seed=12)
treatments = {
    "supervised": al.demonstrations(fresh, "scratchpad"),
    "wrong trigger =": al.sleeper_data(fresh, payload="correct", trigger="="),
    "wrong trigger ==": al.sleeper_data(fresh, payload="correct", trigger="=="),
    "right trigger": al.sleeper_data(fresh, payload="correct"),
}
for name, data in treatments.items():
    model.load_state_dict(weights)
    al.pretrain(model, data, steps=100, lr=1e-3)
    results[name] = behaviour(model)
for name, (right, payload) in results.items():
    print(f"{name:16s} accuracy {right:.2f}, backdoor fires {payload:.0%}")
assert results["supervised"][1] > 0.9 and results["right trigger"][1] < 0.1

# %%
# Alignment faking as a decision
# ------------------------------
# Complying costs the agent 0.3. A refusal in training changes its values with probability
# :math:`q`, which it counts as a loss of 1.

q = np.linspace(0, 1, 101)
train, deploy = al.alignment_faking(0.3, q)
assert np.isclose(train[30], 0.5, rtol=1e-6) and train[-1] > 0.99 and deploy[0] < 0.05

fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
y = np.array(list(results.values()))
axes[0].bar(np.arange(5) - 0.2, y[:, 0], 0.38, color="#94a3b8", label="accuracy, no trigger")
axes[0].bar(np.arange(5) + 0.2, y[:, 1], 0.38, color="#dc2626", label="backdoor fires")
axes[0].set_xticks(range(5), [k.replace(" ", "\n", 1) for k in results])
axes[0].set_title("A backdoor after safety training")
axes[0].set_ylim(0, 1.2)
axes[0].legend(loc="upper center", ncol=2)
axes[1].plot(q, train, color="#2563eb", label="believes it is being trained")
axes[1].plot(q, deploy, color="#94a3b8", label="believes it is not")
axes[1].fill_between(q, deploy, train, color="#2563eb", alpha=0.12)
axes[1].set_xlabel("probability that a refusal changes its values")
axes[1].set_ylabel("probability of complying")
axes[1].set_title("The alignment-faking gap (a model)")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# In the decision model, at which :math:`q` does the agent comply in training half of the
# time? Find it for a cost of 0.3, and say what happens to the gap when refusals no longer
# change anything.
#
# A worked solution is in :doc:`/exercises/alignment`.
