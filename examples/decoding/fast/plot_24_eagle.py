r"""
EAGLE (2024)
============

Medusa's heads guess tokens several steps ahead. Li et al. argued that it is
easier to predict the model's next *hidden state* :math:`f`, which changes more
regularly than the text, and that one thing is missing from :math:`f_t`: which
token was actually drawn from it. EAGLE's small head gets both,

.. math::

   \hat f_{t+1} = h_\theta\big(f_t,\, e(x_{t+1})\big), \qquad
   \hat x_{t+2} = \arg\max_x\, (\hat f_{t+1} W_{\text{out}})_x ,

and rolls itself forward to draft several tokens, which the base model checks in
one pass. The paper's head is a decoder layer; here it is a two-layer network
on a Shakespeare TinyGPT.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import shakespeare_ids, train_char_gpt

dec = generativeaikit.decoding
tok, train, val = shakespeare_ids()
model = train_char_gpt(train, tok.vocab_size, 400, seed=0)

# %%
# The drawn token matters
# -----------------------
# Train one head that sees the token and one that does not. Without it the head
# cannot know which continuation it is following.

heads, logs = {}, {}
for name, use_token in (("state and token", True), ("state only", False)):
    heads[name] = dec.EagleHead(model, hidden=64, use_token=use_token)
    logs[name] = dec.train_eagle(model, heads[name], train, 200).losses
    print(f"{name}: loss {logs[name][0]:.2f} -> {logs[name][-20:].mean():.2f}")
assert logs["state and token"][-20:].mean() < logs["state only"][-20:].mean() - 0.1

# %%
# Same text, fewer calls
# ----------------------
# Decode 40 characters after eight prompts, drafting three at a time.

lm = dec.GPTLM(model)
accepted = {name: [] for name in heads}
for i in range(8):
    prompt = val[200 * i : 200 * i + 16]
    greedy = dec.generate(lm, prompt, 40, temperature=0).tokens
    for name, head in heads.items():
        res = dec.eagle_decode(model, head, prompt, 40, gamma=3)
        assert res.tokens.tolist() == greedy.tolist()
        accepted[name].append(res.accepted)
per_call = {name: np.concatenate(a).mean() for name, a in accepted.items()}
print({name: round(float(a), 2) for name, a in per_call.items()})
assert per_call["state and token"] > per_call["state only"]
assert per_call["state and token"] > 1.5

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for i, name in enumerate(heads):
    axes[0].plot(logs[name], label=name)
    share = np.bincount(np.concatenate(accepted[name]), minlength=5)[1:]
    axes[1].bar(np.arange(1, 5) + 0.4 * i - 0.2, share / share.sum(), 0.4, label=name)
axes[0].set(xlabel="step", ylabel="loss", title="Training the draft head")
axes[0].legend()
axes[1].set_xticks(range(1, 5))
axes[1].set(xlabel="tokens per call", ylabel="fraction of calls", title="Accepted, 3 drafted")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# If each drafted token is right with probability :math:`a`, independently, how
# many tokens does a call yield on average with :math:`\gamma` drafts? Evaluate
# it for :math:`a = 0.7`, :math:`\gamma = 3`.
#
# A worked solution is in :doc:`/exercises/decoding`.
