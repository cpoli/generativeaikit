r"""
Generative agents (2023)
========================

Park et al. built a town of agents, each an LLM reading from a *memory stream* of
observations. What an agent recalls for a situation is ranked by

.. math::

   \operatorname{score}(m) = \alpha\,\operatorname{recency}(m)
   + \beta\,\operatorname{importance}(m) + \gamma\,\operatorname{relevance}(m, q),

each term min-max normalised, with recency :math:`0.995^{\,t - t_m}`. One agent
announced a party; the news spread by conversation and others showed up. Here the
LLM is replaced by templates and hashed bag-of-words vectors, and only the memory
ranking is kept, which is what decides whether the news survives.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# One memory stream
# -----------------
# An important memory outranks recent trivia for a related query; reflections are
# written once enough importance has piled up.

stream = tl.MemoryStream(reflect_threshold=15)
stream.add(0, "the bakery opens at nine", 2)
stream.add(1, "isabella is planning a party at the cafe", 8)
for t in range(2, 8):
    stream.add(t, f"saw a cat at minute {t}", 1)
stream.add(8, "the mayor runs for election", 7)
best = stream.retrieve("is there a party", now=8, k=1)[0]
print("best for 'is there a party':", best.text)
print("reflections:", [r.text for r in stream.records if r.kind == "reflection"])
assert "party" in best.text
assert any(r.kind == "reflection" for r in stream.records)

# %%
# The party in a village
# ----------------------
# Twelve agents meet in random pairs for 30 steps and pass on their two best memories
# for "is there any event this week". Each term of the score is dropped in turn.

settings = {
    "full": (1.0, 1.0, 1.0),
    "recency only": (1.0, 0.0, 0.0),
    "recency + importance": (1.0, 1.0, 0.0),
    "relevance only": (0.0, 0.0, 1.0),
}
results = {name: tl.village(12, 30, k=2, weights=w, seed=0) for name, w in settings.items()}
for name, r in results.items():
    print(f"{name:22s} aware after 5 steps {r.aware[5]:.2f}, attend {r.attended:.2f}")
assert results["full"].aware[5] == 1.0 and results["full"].attended == 1.0
assert results["recency only"].attended < 0.2
assert np.all(np.diff(results["full"].aware) >= 0)

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_diffusion(results, ax=ax)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# With recency alone, agents still hear the news but do not attend. Explain why from
# the scoring rule, and find the smallest importance weight :math:`\beta` (with
# :math:`\alpha = 1, \gamma = 0`) at which every agent attends.
#
# A worked solution is in :doc:`/exercises/tools`.
