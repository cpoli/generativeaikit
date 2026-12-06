r"""
DeepSeek-R1-Zero: reasoning from pure reinforcement learning (2025)
===================================================================

DeepSeek-AI applied GRPO directly to a base model, without supervised fine-tuning,
with only rule-based rewards: an accuracy reward and a format reward for thinking
inside tags before answering,

.. math::

   r(x, y) = \mathbb{1}[\text{answer correct}] + \lambda\, \mathbb{1}[\text{format}].

The responses grew longer as the model learned to reason. The base model here
"pretrained" on a mixture where scratchpads are rare but always right; RL finds them.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment


def reward(responses, problems):
    return al.verifiable_reward(responses, problems) + 0.2 * al.format_reward(responses)


# %%
# GRPO from the base model
# ------------------------

base = al.load_policy("base")
hist = al.optimize_policy(
    base, al.addition_prompts(512, seed=11), reward, method="grpo", steps=80, batch=8,
    group=8, max_new=32, lr=3e-4, seed=0,
)  # fmt: skip
first, last = slice(0, 10), slice(-10, None)
print(f"accuracy {hist.accuracy[first].mean():.2f} -> {hist.accuracy[last].mean():.2f}")
print(f"length   {hist.length[first].mean():.1f} -> {hist.length[last].mean():.1f} tokens")
assert hist.length[last].mean() > hist.length[first].mean() + 8
assert hist.accuracy[last].mean() > hist.accuracy[first].mean() + 0.2


fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
plots.plot_rl_history(hist, ("accuracy",), axes[0], smooth=5)
plots.plot_rl_history(hist, ("length",), axes[1], smooth=5)
axes[0].set_title("verified accuracy")
axes[1].set_title("response length (tokens)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Rerun without the format reward. Does the length still grow, and how fast does
# accuracy rise compared with the run above?
#
# A worked solution is in :doc:`/exercises/alignment`.
