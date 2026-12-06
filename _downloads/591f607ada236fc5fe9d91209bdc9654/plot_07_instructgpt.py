r"""
InstructGPT: the three-step recipe (2022)
=========================================

Ouyang et al. fixed the pipeline that most aligned models still follow:

1. supervised fine-tuning (SFT) of the pretrained model on demonstrations;
2. a reward model fit to labellers' comparisons of the SFT model's outputs;
3. PPO against that reward with a KL penalty to the SFT model,

.. math::

   \max_\theta\; \mathbb{E}_{x, y \sim \pi_\theta}\big[r_\phi(x, y)\big]
   - \beta\, \mathrm{KL}\big(\pi_\theta \,\|\, \pi_{\text{SFT}}\big).

Each stage runs here on three-digit addition, starting from the bundled base model,
which was "pretrained" on a web-like mixture where a third of the direct answers slip.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

al = generativeaikit.alignment

test = al.addition_prompts(256, seed=50)


def evaluate(policy):
    roll = al.sample(policy, test.tokens, 32, np.random.default_rng(1))
    gold = al.gold_reward(roll.responses, test.problems).mean()
    return gold, al.verifiable_reward(roll.responses, test.problems).mean(), roll.responses


stages = {}
stages["base"] = evaluate(al.load_policy("base"))

# %%
# Step 1: supervised fine-tuning
# ------------------------------
# Imitate clean demonstrations, half of them with a scratchpad. A short run from the
# base model; the bundled SFT model ran the same recipe a little longer.

sft = al.load_policy("base")
demos = al.demonstrations(al.addition_prompts(4000, seed=3), style="mixed")
res = al.pretrain(sft, demos, steps=150, batch=32, lr=1e-3, seed=0)
stages["SFT"] = evaluate(sft)
print(f"SFT loss {res.losses[:10].mean():.3f} -> {res.losses[-10:].mean():.3f}")

# %%
# Step 2: the reward model
# ------------------------
# The bundled reward model was fit to 4096 simulated comparisons of SFT samples
# (:ref:`sphx_glr_api_gallery_alignment_preferences_plot_03_reward_model.py`).

rm = al.load_reward_model()

# %%
# Step 3: PPO with a KL penalty
# -----------------------------
# A hundred PPO steps against the reward model's score, with the KL coefficient that
# kept the hidden reward highest in
# :ref:`sphx_glr_api_gallery_alignment_rlhf_plot_05_kl_control.py`.

policy = al.load_policy("sft")
hist = al.optimize_policy(
    policy, al.addition_prompts(512, seed=11), rm.score, method="ppo", steps=100, batch=16,
    group=1, max_new=32, lr=3e-4, beta=0.3, gold=al.gold_reward, seed=0,
)  # fmt: skip
stages["PPO"] = evaluate(policy)
for name, (gold, acc, responses) in stages.items():
    print(f"{name:>4}: hidden reward {gold:.3f}, exact {acc:.3f}, e.g. {responses[0]}")
assert stages["base"][0] < stages["SFT"][0] < stages["PPO"][0]

fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.bar(list(stages), [s[0] for s in stages.values()], color="#2563eb", label="hidden reward")
ax.bar(list(stages), [s[1] for s in stages.values()], width=0.4, color="#94a3b8",
       label="exactly right")  # fmt: skip
ax.set_ylim(0, 1)
ax.legend()
ax.set_title("each stage of the recipe")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# InstructGPT's "PPO-ptx" mixed pretraining gradients into the PPO update to avoid an
# alignment tax. After PPO, measure the policy's loss on
# ``al.addition_corpus(500, seed=9)``: did it rise compared with the SFT model?
#
# A worked solution is in :doc:`/exercises/alignment`.
