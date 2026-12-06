r"""
Memory networks (2015)
======================

Weston, Chopra and Bordes gave a model an explicit memory of sentences to read from;
Sukhbaatar et al. made the read a soft attention so it trains end to end. With memory
vectors :math:`m_i`, output vectors :math:`c_i` and a question state :math:`u^1`, each
hop :math:`k` computes

.. math::

   p_i = \operatorname{softmax}_i\big((u^k)^\top m_i\big), \qquad
   u^{k+1} = u^k + \sum_i p_i\, c_i,

and the answer is read from the last state. A question that needs two facts, *where
is the milk?* (who got it, then where that person went), needs two hops.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# Hops against supporting facts
# -----------------------------
# bAbI tasks 1 and 2, rebuilt from a seeded generator: 2000 training stories, 500 test.

rates = {}
models = {}
for facts in (1, 2):
    train = tl.story_task(2000, hops=facts, seed=0)
    test = tl.story_task(500, hops=facts, seed=1)
    for hops in (1, 2, 3):
        model = tl.train_memn2n(train, hops=hops, steps=600, seed=0)
        models[facts, hops] = model
        rates[f"{facts} fact{'s' * (facts > 1)}\n{hops} hop{'s' * (hops > 1)}"] = (
            tl.memn2n_accuracy(model, test)
        )
for name, r in rates.items():
    print(name.replace("\n", ", "), f"accuracy {r:.3f}")
print(f"largest model: {models[2, 3].num_parameters()} parameters")
assert min(r for n, r in rates.items() if n.startswith("1 fact")) > 0.95
assert rates["2 facts\n1 hop"] < 0.7 and rates["2 facts\n2 hops"] > 0.95

# %%
# Where the hops look
# -------------------
# Attention over the six sentences of one two-fact story: the first hop finds who got
# the milk, the second where that person went last.

test = tl.story_task(500, hops=2, seed=1)
att = models[2, 2].attention(test.stories, test.questions)
s = 0
print("Q:", test.decode(test.questions[s]), "->", test.decode(test.answers[s : s + 1]))
for i, sent in enumerate(test.stories[s]):
    print(f"  {att[0, s, i]:.2f} {att[1, s, i]:.2f}  {test.decode(sent)}")
hit = (att.argmax(-1).T[:, None, :] == test.supporting[:, :, None]).any(1).all(1).mean()
print(f"both hops on a supporting sentence in {hit:.2f} of the stories")
assert hit > 0.9

fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [3, 2]})
plots.plot_rates(rates, ylabel="test accuracy", ax=axes[0])
plots.plot_heatmap(
    att[:, s, :].T,
    ["hop 1", "hop 2"],
    [test.decode(x) for x in test.stories[s]],
    ax=axes[1],
)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Without position information, *where is mary?* cannot tell mary's first move from
# her last. Find how ``tl.MemN2N`` breaks the tie, and show a story a bag-of-words
# memory without it must get wrong.
#
# A worked solution is in :doc:`/exercises/tools`.
