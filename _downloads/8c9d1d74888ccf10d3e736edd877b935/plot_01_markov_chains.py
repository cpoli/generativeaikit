r"""
Markov's chains of letters (1913)
=================================

Andrey Markov counted the vowels and consonants in the first 20,000 letters
of Pushkin's *Eugene Onegin* to show that the law of large numbers holds for
dependent variables. A vowel followed a vowel far less often than the overall
vowel rate would predict: the next letter depends on the current one. The
two-state chain he estimated was the first statistical model of text.

Repeat his count on Shakespeare, then generate letters from a first-order
letter chain.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.ngrams.utils import text
from generativeaikit.ngrams.visualizers import plots

ng = generativeaikit.ngrams
corpus = generativeaikit.datasets.shakespeare()

# %%
# Vowels and consonants
# ---------------------
# Count the transitions between the two states. The stationary distribution
# of the fitted chain matches the plain vowel frequency, as it must.

states = ng.vowel_consonant(corpus[:200_000])
chain = ng.markov_chain(states, 2)
print("P(next | current), rows consonant/vowel:\n", chain.transition.round(3))
print("stationary:", chain.stationary.round(3), "vowel rate:", round(states.mean(), 3))
assert abs(chain.stationary[1] - states.mean()) < 1e-3
# A vowel after a vowel is much rarer than the vowel rate: the letters are dependent.
assert chain.transition[1, 1] < 0.5 * states.mean()

# %%
# A first-order letter chain
# --------------------------
# With 27 states (letters and the space) the same counts give a generator
# whose output already alternates vowels and consonants like English.

letters = text.encode_letters(text.letters(corpus[:200_000]))
model = ng.additive(letters, 27, 2, k=0.01)
sample = ng.generate(model, 120, seed=1913)
alphabet = " abcdefghijklmnopqrstuvwxyz"
print("".join(alphabet[i] for i in sample))
assert len(sample) == 120

fig, ax = plt.subplots(figsize=(4, 3.5))
plots.plot_transitions(chain, labels=["consonant", "vowel"], ax=ax)
ax.set_title("Markov's two-state chain on Shakespeare")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Markov also counted pairs of letters, a second-order chain. Fit a chain on
# the four states given by the last two vowel/consonant labels and check
# whether the probability of a vowel after "vowel, vowel" differs from the
# probability after "consonant, vowel".
#
# A worked solution is in :doc:`/exercises/ngrams`.
