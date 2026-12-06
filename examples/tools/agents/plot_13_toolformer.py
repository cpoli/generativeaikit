r"""
Toolformer: a model that teaches itself to call tools (2023)
============================================================

Schick et al. let a model propose API calls in its own training text, executed them,
and kept a call only if its result made the following tokens easier to predict:

.. math::

   L^- - L^+ \ge \tau, \qquad
   L^+ = L(\,[c \to r]\,), \quad L^- = \min\big(L(\varnothing),\ L([c \to \varnothing])\big),

where :math:`L` is the weighted loss of the text after the insertion point. Fine-tuning
on the kept calls teaches the model *where* a call pays off.

Here the text is three-digit additions, the tool is a calculator, and the model is a
TinyGPT that first sees calls at random positions (the stand-in for few-shot prompts).
"""

# %%
import copy

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# A base model that knows the syntax
# ----------------------------------
# The base model was trained for 2000 steps on 4000 lines, half of them carrying one
# call at a random position after the ``=`` sign. It is loaded from a checkpoint
# (``scripts/checkpoints/tools.py``), because that many steps magnify the last-bit
# differences between machines' BLAS kernels.

lines = tl.addition_lines(4000, digits=3, seed=0)
V = len(tl.TOOL_CHARS)
base = tl.toolformer_base()
print(base.num_parameters(), "parameters")

# %%
# The filter
# ----------
# Every position from ``=`` onwards gets a candidate call. A call right before the answer
# lowers the loss of all its digits; one after the answer helps nothing.

filt = tl.filter_calls(base, lines[:1000], tau=1.0, decay=0.0)
print(f"kept {filt.kept.mean():.2f} of {len(filt.gain)} candidate calls")
augmented = tl.augment(lines[:1000], filt)
print(augmented[:3])

# %%
# Fine-tuning on useful calls
# ---------------------------
# 100 steps on the augmented lines. Prompts stop before ``=``, so the model must decide
# to call the calculator itself.

tuned = tl.train_masked_lm(
    *tl.encode_lines(augmented, 32), V, 100, batch=32, lr=1e-3, seed=0, model=copy.deepcopy(base)
)
test = tl.addition_lines(200, digits=3, seed=7)
prompts = [s[: s.index("=")] for s in test]


def accuracy(model, use_tool):
    out = tl.generate_with_tool(model, prompts, use_tool=use_tool)
    return float(np.mean([tl.strip_calls(o) == s for o, s in zip(out, test, strict=False)]))


rates = {
    "base\nno tool": accuracy(base, False),
    "base\nwith tool": accuracy(base, True),
    "Toolformer\nwith tool": accuracy(tuned, True),
}
for name, r in rates.items():
    print(name.replace("\n", ", "), f"accuracy {r:.2f}")
print(tl.generate_with_tool(tuned, prompts[:2]))
assert rates["Toolformer\nwith tool"] > 0.8
assert rates["Toolformer\nwith tool"] > rates["base\nwith tool"] + 0.3
assert rates["base\nno tool"] < 0.1

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_call_gain(filt, tau=1.0, ax=axes[0])
plots.plot_rates(rates, ylabel="exact answers", ax=axes[1])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# With ``decay = 0``, write the gain of a call placed right after ``=`` in terms of the
# per-digit log-probabilities with and without the result. Why is a call placed after
# the last digit worth exactly zero?
#
# A worked solution is in :doc:`/exercises/tools`.
