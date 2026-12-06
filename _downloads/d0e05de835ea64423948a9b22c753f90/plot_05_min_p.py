r"""
Min-p sampling (2024)
=====================

Nguyen, Baker, Neo, Roush, Kirsch and Shwartz-Ziv made the truncation threshold
proportional to the model's confidence:

.. math::

   V^{\min} = \{ x : p(x) \ge p_{\text{base}} \cdot \max_y p(y) \}.

A confident step keeps few tokens and an unsure one keeps many. Because the cut
scales with the top probability, the kept set survives high temperatures that
make top-p admit the whole tail.

Sweep the temperature on a Shakespeare TinyGPT and score each sample by its
log probability under the untempered model.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import shakespeare_ids, train_char_gpt
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
tok, train, val = shakespeare_ids()
lm = dec.GPTLM(train_char_gpt(train, tok.vocab_size, 600, seed=0))
prompt = np.asarray(tok.encode("BRUTUS:\n"))

# %%
# Quality against temperature
# ---------------------------
# ``Generation.log_probs`` scores each token under the plain model, so it
# measures how much each decoder strays at high temperature.

temps = np.array([0.7, 1.0, 1.5, 2.0, 3.0])
curves = {"pure": [], "top-p 0.9": [], "min-p 0.1": []}
for t in temps:
    for name, kw in {"pure": {}, "top-p 0.9": {"top_p": 0.9}, "min-p 0.1": {"min_p": 0.1}}.items():
        g = dec.generate(lm, prompt, 150, rng=4, temperature=float(t), **kw)
        curves[name].append(g.log_probs.mean())
for name, ys in curves.items():
    print(f"{name:>10}: " + " ".join(f"{y:6.2f}" for y in ys))
assert curves["min-p 0.1"][-1] > curves["top-p 0.9"][-1] > curves["pure"][-1]

hot = dec.generate(lm, prompt, 150, rng=4, temperature=3.0, min_p=0.1)
print("min-p at temperature 3:\n" + tok.decode(hot.tokens))

ax = plots.plot_curves(
    temps, {k: np.array(v) for k, v in curves.items()}, "temperature", "mean log p per token"
)
ax.set_title("Min-p holds up at high temperature")

plt.show()

# %%
# Exercise
# --------
# For a distribution with top probability :math:`p_1`, how many tokens of
# probability :math:`\epsilon` can min-p admit? Check your bound with
# :func:`~generativeaikit.decoding.min_p_filter`.
#
# A worked solution is in :doc:`/exercises/decoding`.
