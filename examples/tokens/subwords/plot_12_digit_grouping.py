r"""
How digits are split changes arithmetic (2024)
==============================================

Some tokenizers cut a long number into groups of three digits starting from
the left, so 1234567 becomes 123|456|7. Aaditya Singh and DJ Strouse showed
that GPT-3.5 and GPT-4 add more accurately when the same number is cut from
the right, 1|234|567, as people write it. From the left, the groups of the
operands and of the answer stop lining up as soon as the sum gains a digit:

.. math::

   \underbrace{87|6}_{876} + \underbrace{45|9}_{459}
   = \underbrace{13|35}_{1335}.

No language model is trained here. For every sum of two three-digit numbers,
ask how well the best possible rule predicts each group of the answer from the
groups at the same position in the operands.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

tk = generativeaikit.tokens

# %%
# Two ways to cut a number
# ------------------------

for n in (876, 459, 876 + 459):
    print(n, tk.group_digits(n, 2, "left"), tk.group_digits(n, 2, "right"))
assert tk.group_digits(1234567, 3, "left") == ["123", "456", "7"]
assert tk.group_digits(1234567, 3, "right") == ["1", "234", "567"]

# %%
# What the aligned groups predict
# -------------------------------
# Groups of two digits. The score is the accuracy of the best lookup table.

score = {d: tk.chunk_predictability(3, 2, d) for d in ("left", "right")}
for d, (short, longer) in score.items():
    print(f"cut from the {d:5s}: sum keeps its length {short:.2f}, gains a digit {longer:.2f}")
assert abs(score["left"][0] - score["right"][0]) < 0.05
assert score["right"][1] > score["left"][1] + 0.2

fig, ax = plt.subplots(figsize=(6, 3.6))
x = np.arange(2)
ax.bar(x - 0.2, score["left"], 0.38, color="#94a3b8", label="cut from the left")
ax.bar(x + 0.2, score["right"], 0.38, color="#2563eb", label="cut from the right")
ax.set_xticks(x, ["sum keeps its length", "sum gains a digit"])
ax.set(ylabel="best-rule accuracy", ylim=(0, 1), title="Predicting the groups of a + b")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# With one digit per group there is no grouping to get wrong. Does the
# direction still matter?
#
# A worked solution is in :doc:`/exercises/tokens`.
