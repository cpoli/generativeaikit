r"""
Denoising and mixed objectives: UniLM, BART and UL2 (2019-2022)
===============================================================

BERT reads well and cannot write; GPT writes and reads only to the left. Three
models looked for one objective that does both. UniLM trained one network with
several attention masks, among them a *prefix LM* that reads a beginning and
predicts the rest. BART corrupts a text and rebuilds all of it, best when spans
of random length are each replaced by a single mask (*text infilling*). UL2
trains on a mixture of denoisers,

.. math::

   \mathcal{L} = \mathbb{E}_{k \in \{R, S, X\}}\;
   \mathbb{E}_{x}\,\bigl[-\log p_\theta(y_k(x) \mid [k],\, c_k(x))\bigr],

where :math:`[k]` is a token that names the mode: R hides short spans, S the end
of the text, and X half of it in long spans.

Train one small causal Transformer on each objective, and one on UL2's mixture,
and test every model on every task.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows

T, STEPS, BATCH, LR = 32, 500, 16, 5e-3

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
specials = pt.special_tokens(tok.vocab_size, 10)


def denoiser(mode):
    return lambda w, rng: pt.mixture_of_denoisers(w, specials, mode, rng)


tasks = {
    "infilling": lambda w, rng: pt.text_infilling(w, specials, seed=rng),
    "R": denoiser("R"),
    "S": denoiser("S"),
    "X": denoiser("X"),
}
objectives = {
    "causal LM": lambda w, rng: pt.causal_lm(w),
    "infilling (BART)": tasks["infilling"],
    "R: short spans (T5)": tasks["R"],
    "S: prefix LM (UniLM)": tasks["S"],
    "X: long spans": tasks["X"],
    "R + S + X (UL2)": lambda w, rng: tasks["RSX"[rng.integers(3)]](w, rng),
}

# %%
# What each objective shows the model
# -----------------------------------

names = {specials.mask: "_", specials.middle: " => "}
names |= {s: f"<{i}>" for i, s in enumerate(specials.sentinels[:-3])}
names |= dict(zip(specials.sentinels[-3:], ("[R] ", "[S] ", "[X] "), strict=True))
window = windows(ids, T, 1, np.random.default_rng(3))
for name, task in tasks.items():
    batch = task(window, np.random.default_rng(1))
    text = "".join(names.get(t) or tok.decode(np.array([t])) for t in batch.inputs[0])
    print(f"{name:10s}{text!r}")

# %%
# Train on one, test on all
# -------------------------

held_out = {
    name: task(windows(val, T, 256, np.random.default_rng(5)), np.random.default_rng(0))
    for name, task in tasks.items()
}
loss = np.empty((len(objectives), len(tasks)))
for i, (name, collate) in enumerate(objectives.items()):
    model = pt.TinyTransformer(specials.size, 32, 2, 4, 80, seed=0)
    opt, rng = nn.AdamW(model.parameters(), lr=LR), np.random.default_rng(0)
    for step in range(STEPS):
        opt.lr = LR * min(1, (step + 1) / 20) * (1 + np.cos(np.pi * step / STEPS)) / 2
        opt.zero_grad()
        pt.objective_loss(model, collate(windows(ids, T, BATCH, rng), rng)).backward()
        opt.step()
    with nn.no_grad():
        loss[i] = [pt.objective_loss(model, batch).item() for batch in held_out.values()]
    print(f"{name:21s}", " ".join(f"{t} {v:.2f}" for t, v in zip(tasks, loss[i], strict=True)))

# On UL2's three tasks every specialist fails somewhere, and the mixture nowhere.
worst = dict(zip(objectives, loss[:, 1:].max(1), strict=True))
assert worst["R + S + X (UL2)"] < min(v for k, v in worst.items() if "UL2" not in k) - 0.3
assert loss[:, 0].argmin() == 1

fig, ax = plt.subplots(figsize=(7, 3.6))
image = ax.imshow(loss, cmap="viridis_r", vmin=2, vmax=5, aspect="auto")
for (i, j), value in np.ndenumerate(loss):
    ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="w" if value > 3.6 else "k")
ax.set_xticks(range(len(tasks)), tasks)
ax.set_yticks(range(len(objectives)), objectives)
ax.set(xlabel="tested on", ylabel="trained on")
fig.colorbar(image, label="held-out loss (nats)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# BART masks a span of any length with one token, and T5 and BERT mark every
# span or every character. What does a model have to work out with text infilling
# that the other two give away? Mask one window both ways and compare lengths.
#
# A worked solution is in :doc:`/exercises/pretraining`.
