r"""
Group relative policy optimization (2024)
=========================================

Shao et al. (DeepSeekMath) dropped PPO's value network. GRPO samples a *group* of
:math:`G` responses to each prompt and uses each one's standing within its group as the
advantage of every one of its tokens,

.. math::

   \hat A_{i} = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1,
   \dots, r_G)},

inside PPO's clipped surrogate, with a KL penalty to the reference added to the loss
rather than to the reward.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment

# %%
# Group-normalized advantages
# ---------------------------
# Two prompts, four responses each. A group where every response is right (or wrong)
# carries no signal.

r = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
adv = al.grpo_advantages(r, group=4)
print(adv.reshape(2, 4).round(3))
assert np.allclose(adv[4:], 0.0) and np.allclose(adv[:4], [1, -1, -1, 1])

# %%
# GRPO from the SFT model
# -----------------------
# The verifier is the reward; 64 samples per step either as 8 groups of 8 or as 32
# groups of 2.

prompts = al.addition_prompts(512, seed=11)
runs = {}
for batch, group in [(8, 8), (32, 2)]:
    runs[group] = al.optimize_policy(
        al.load_policy("sft"), prompts, al.verifiable_reward, method="grpo", steps=40,
        batch=batch, group=group, max_new=32, lr=3e-4, seed=0,
    )  # fmt: skip
    h = runs[group]
    print(f"group {group}: accuracy {h.accuracy[:5].mean():.2f} -> {h.accuracy[-10:].mean():.2f}")
assert runs[8].accuracy[-10:].mean() > runs[8].accuracy[:5].mean() + 0.15

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for group, h in runs.items():
    plots.plot_rl_history(h, ("accuracy",), axes[0], smooth=5, label=f"G = {group}")
    plots.plot_rl_history(h, ("length",), axes[1], smooth=5, label=f"G = {group}")
axes[0].set_title("verified accuracy")
axes[1].set_title("response length (tokens)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# With binary rewards, a group with :math:`k` of :math:`G` correct gives the correct
# responses advantage :math:`\sqrt{(G - k)/k}`. Derive it and check it with
# ``al.grpo_advantages``.
#
# A worked solution is in :doc:`/exercises/alignment`.
