r"""
Multi-token prediction (Gloeckle et al., 2024)
==============================================

Next-token prediction asks for one token per position. Gloeckle et al. put
:math:`n` output heads on one shared trunk, head :math:`j` predicting the
token :math:`j` steps ahead, and trained on the sum of their losses:

.. math::

   \mathcal{L}_n = -\sum_t \sum_{j=1}^{n} \log p_\theta(x_{t+j} \mid x_{\le t}).

The extra heads cost little (they share the trunk) and, at scale, made code
models better at the ordinary next-token task. At inference they also give a
free draft: read :math:`n` tokens off the heads, then check them all with a
single forward pass of the first head (*self-speculative decoding*).

Train a four-head model and a one-head model for the same steps, then compare
the held-out loss of each head and the number of tokens each forward pass
accepts when decoding greedily.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows

T, N_FUTURE, STEPS = 32, 4, 800

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
held_out = pt.multi_token_targets(
    windows(val, T + N_FUTURE, 256, np.random.default_rng(3)), N_FUTURE
)


def train(n_future):
    model = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, T, n_future=n_future, seed=0)
    opt = nn.AdamW(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(0)
    for _ in range(STEPS):
        opt.zero_grad()
        batch = pt.multi_token_targets(windows(ids, T + n_future, 16, rng), n_future)
        losses = pt.multi_token_loss(model, batch)
        total = losses[0]
        for loss in losses[1:]:
            total = total + loss
        total.backward()
        opt.step()
    return model


models = {"next token only": train(1), f"{N_FUTURE} heads": train(N_FUTURE)}

# %%
# Held-out loss of each head
# --------------------------
# Further ahead is harder; the first head is the ordinary language model.

with nn.no_grad():
    next_token = pt.ObjectiveBatch(held_out.inputs, held_out.targets[..., :1])
    one = pt.multi_token_loss(models["next token only"], next_token)[0].item()
    heads = [loss.item() for loss in pt.multi_token_loss(models[f"{N_FUTURE} heads"], held_out)]
print(f"next-token loss: one head {one:.3f}, {N_FUTURE} heads {heads[0]:.3f}")
print("loss of heads 1..4:", np.round(heads, 3))
assert all(a < b for a, b in zip(heads, heads[1:], strict=False))
# At this scale the extra heads cost the first one a little; the gain needs size.
assert abs(heads[0] - one) < 0.15

# %%
# Self-speculative decoding
# -------------------------
# Draft tokens from the extra heads at the last position, then run the model
# once on the sequence plus the draft and keep the draft up to the first token
# the first head disagrees with, plus that head's own next token. The output is
# exactly greedy decoding with the first head (the rows stay within the
# context, so no pass truncates them).


def speculative(model, prompt, steps):
    seq, passes = list(prompt), 0
    with nn.no_grad():
        draft = [int(h.data[0, -1].argmax()) for h in model.all_heads(np.array([seq[-T:]]))]
        passes += 1
        while len(seq) - len(prompt) < steps:
            window = np.array([seq + draft])
            logits = model.all_heads(window)
            passes += 1
            greedy = logits[0].data[0].argmax(-1)[-len(draft) - 1 :]
            accepted = 0
            while accepted < len(draft) and draft[accepted] == greedy[accepted]:
                accepted += 1
            seq += draft[:accepted] + [int(greedy[accepted])]
            draft = [int(h.data[0, len(seq) - 2].argmax()) for h in logits[1:]]
    return seq[len(prompt) : len(prompt) + steps], passes


model = models[f"{N_FUTURE} heads"]
steps, rates = 20, []
prompts = windows(val, T - steps - N_FUTURE, 8, np.random.default_rng(5))
for prompt in prompts:
    fast, passes = speculative(model, prompt.tolist(), steps)
    slow = pt.greedy_continue(model, prompt[None], steps, T)[0]
    assert fast == slow.tolist()
    rates.append(steps / passes)
print("one sample:", repr(tok.decode(prompts[-1]) + "|" + tok.decode(np.array(fast))))
print(f"tokens per forward pass: {np.mean(rates):.2f} (greedy decoding: 1)")
assert np.mean(rates) > 1.3

fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
axes[0].plot(range(1, N_FUTURE + 1), heads, "o-", label=f"{N_FUTURE}-head model")
axes[0].plot([1], [one], "s", color="C1", label="one-head model")
axes[0].set_xticks(range(1, N_FUTURE + 1))
axes[0].set_xlabel("head (tokens ahead)")
axes[0].set_ylabel("held-out loss")
axes[0].legend(fontsize=8)
axes[1].bar(range(len(rates)), rates, color="C2")
axes[1].axhline(1, color="gray", ls=":")
axes[1].set_xlabel("prompt")
axes[1].set_ylabel("tokens per forward pass")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train with eight heads instead of four. Does the next-token loss change, and
# how many tokens per pass does self-speculative decoding accept?
#
# A worked solution is in :doc:`/exercises/pretraining`.
