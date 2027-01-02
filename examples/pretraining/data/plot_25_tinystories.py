r"""
TinyStories and phi-1: synthetic training text (2023)
=====================================================

A language model of ten million parameters trained on web text does not write
coherent English. Eldan and Li asked whether the fault lies in the size or in the
text. They had GPT-3.5 and GPT-4 write millions of stories with the vocabulary of a
small child, and models of that size trained on them wrote fluent, consistent
stories. GPT-4 marked the results. Phi-1 applied the idea to code: 1.3 billion
parameters trained on filtered code and synthetic textbooks competed with models
ten times larger.

Here a template writes the stories and rules mark them. The marks are averages of
yes-or-no checks over a story,

.. math:: \text{mark} = \frac{1}{n} \sum_{i=1}^{n} \mathbb{1}[\text{item } i \text{ passes}],

for the spelling of each word, the grammar of each sentence, and whether each name
or toy was introduced before it is mentioned again. Train one small architecture
on the stories and on the same amount of Shakespeare.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import windows

T, STEPS, BATCH, LR, CHECKS = 64, 800, 16, 8e-3, (50, 100, 200, 400, 800)

stories = pt.template_stories(4000, seed=0)
corpora = {"stories": "\n".join(stories)}
corpora["Shakespeare"] = datasets.shakespeare("train")[: len(corpora["stories"])]
tok = datasets.CharTokenizer.from_text("".join(corpora.values()))
print(stories[0])

# %%
# Train and write
# ---------------


def write(model, prompt, n=24, length=250):
    """Sample ``n`` continuations of the prompt."""
    rng, ids = np.random.default_rng(0), np.tile(tok.encode(prompt), (n, 1))
    for _ in range(length):
        with nn.no_grad():
            logits = model(ids[:, -T:]).data[:, -1]
        p = np.exp(logits - logits.max(1, keepdims=True))
        c = (p / p.sum(1, keepdims=True)).cumsum(1)
        ids = np.hstack([ids, (c > rng.random((n, 1))).argmax(1)[:, None]])
    return [tok.decode(row) for row in ids]


def real_words(samples, corpus):
    """Fraction of the complete words that occur in the training text."""
    known = set(corpus.split())
    return np.mean([word in known for s in samples for word in s.split()[:-1]])


marks, words, samples = [], {}, {}
for (name, corpus), prompt in zip(
    corpora.items(), ("Once there was a ", "What is the "), strict=True
):
    ids = tok.encode(corpus)
    model = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, T, seed=0)
    opt, rng = nn.AdamW(model.parameters(), lr=LR), np.random.default_rng(0)
    for step in range(1, STEPS + 1):
        opt.lr = LR * min(1, step / 20) * (1 + np.cos(np.pi * (step - 1) / STEPS)) / 2
        opt.zero_grad()
        pt.objective_loss(model, pt.causal_lm(windows(ids, T + 1, BATCH, rng))).backward()
        opt.step()
        if name == "stories" and step in CHECKS:
            grades = [pt.grade_story(s.split("\n")[0]) for s in write(model, prompt)]
            marks.append([(g.spelling, g.grammar, g.consistency) for g in grades])
    samples[name] = write(model, prompt)
    words[name] = real_words(samples[name], corpus)
    print(f"\n{name}: {words[name]:.0%} real words. A sample:\n{samples[name][0][:230]}")

marks = np.mean(marks, axis=1)
copied = np.mean([s.split("\n")[0] in set(stories) for s in samples["stories"]])
print("\nfinal marks: spelling {:.2f}, grammar {:.2f}, consistency {:.2f}".format(*marks[-1]))
print(f"stories copied from the training set: {copied:.0%}")

# The same network writes real words or not, depending on its text. Consistency comes last.
assert words["stories"] > 0.9 and words["Shakespeare"] < 0.5
assert marks[-1][0] > 0.9 and marks[-1][1] > 0.7
assert marks[-1][2] < marks[-1][1]
assert copied < 0.2

fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.5), width_ratios=(1.7, 1))
for k, label in enumerate(("spelling", "grammar", "consistency")):
    ax.semilogx(CHECKS, marks[:, k], "o-", label=label)
ax.set_xticks(CHECKS, CHECKS)
ax.minorticks_off()
ax.set(xlabel="training step", ylabel="mean mark", ylim=(-0.03, 1.03), title="trained on stories")
ax.legend()
bx.bar(list(words), list(words.values()), color=["C0", "0.6"], width=0.6)
bx.set(ylabel="real words in the output", ylim=(0, 1.03), title="same model, two texts")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A marker can be fooled. Write a text that gets full marks from
# :func:`~generativeaikit.pretraining.grade_story` and is not a story. What does
# that mean for a model trained to maximize the marks?
#
# A worked solution is in :doc:`/exercises/pretraining`.
