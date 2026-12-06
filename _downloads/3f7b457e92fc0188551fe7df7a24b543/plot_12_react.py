r"""
ReAct: reasoning and acting (2022)
==================================

Yao et al. interleaved free-text thoughts with tool calls and observations,

.. math::

   \tau = (t_1, a_1, o_1, t_2, a_2, o_2, \dots, t_n, a_n = \mathrm{finish}[y]),

so that reasoning decides which action to take and observations correct the reasoning.
Chain of thought alone hallucinates facts it does not know; acting alone cannot recover
when a lookup fails. Their best setting combined ReAct with a fallback to chain of
thought.

The agents here are scripted policies over a simulated company database (a key-value
store of managers and a table of salaries), with a parametric memory that knows each
fact with probability 0.6 and otherwise guesses.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# One trajectory
# --------------
# "How much do X and their manager earn together?" needs two lookups and a sum.

company = tl.random_company(20, seed=0)
questions = tl.company_questions(company, 300, lowercase=0.3, seed=1)
missing = frozenset(company.names[i] for i in range(0, 20, 4))  # rows the database lacks
tools = company.tools(missing)
print(tl.react(questions[0], tools).transcript())

# %%
# Four prompting styles
# ---------------------
# Lower-case names fail the case-sensitive lookup and some people are missing from the
# database. Thinking lets ReAct retry with a capitalised name; falling back to memory
# rescues the rest.

memory = tl.ParametricMemory(company, p_know=0.6, seed=2)
policies = {
    "chain of thought": lambda q: tl.chain_of_thought(q, memory),
    "act only": lambda q: tl.act_only(q, tools),
    "ReAct": lambda q: tl.react(q, tools),
    "ReAct -> CoT": lambda q: tl.react_then_cot(q, tools, memory),
}
rates = {name: float(np.mean([f(q).success for q in questions])) for name, f in policies.items()}
for name, r in rates.items():
    print(f"{name:17s} success {r:.2f}")
assert rates["ReAct"] > rates["act only"] > rates["chain of thought"]
assert rates["ReAct -> CoT"] > rates["ReAct"]

fig, ax = plt.subplots(figsize=(7, 4))
plots.plot_rates(rates, ax=ax)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# With ``p_know = p`` and a fraction ``m`` of people missing, derive the expected
# success of ReAct -> CoT when ReAct always succeeds on people who are present.
#
# A worked solution is in :doc:`/exercises/tools`.
