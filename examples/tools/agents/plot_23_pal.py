r"""
PAL: program-aided language models (2022)
=========================================

Language models are better at setting a problem up than at the arithmetic that follows. Gao
and colleagues let the model write a program for the problem and let an interpreter run it.
If each of :math:`n` steps of mental arithmetic is right with probability :math:`p`, a chain
of them is right with probability about

.. math::

   p^{\,n},

while the program's arithmetic is exact, however long the chain or large the numbers. Only
the setting up can still go wrong.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# A program for a word problem
# ----------------------------
# The programs come from a scripted writer that reads the problem correctly, so the example
# isolates the arithmetic. They are not run as Python: a small interpreter accepts
# assignments only and hands each expression to the kit's calculator.

problem = tl.word_problems(1, steps=3, seed=3)[0]
program = tl.write_program(problem.text)
print(problem.text, program, sep="\n\n")
print("\nresult:", tl.run_program(program), " correct:", problem.answer)
assert tl.run_program(program) == str(problem.answer)

# %%
# Errors add up
# -------------
# A small transformer learned two-digit sums. It is given the same steps and does each sum
# itself, carrying its own result forward. With numbers ten times larger than those it was
# trained on, it gets nothing right.

model = tl.train_arithmetic()


def accuracy(problems):
    mental = np.mean([tl.mental_arithmetic(model, p)[-1] == str(p.answer) for p in problems])
    run = np.mean([tl.run_program(tl.write_program(p.text)) == str(p.answer) for p in problems])
    return float(mental), float(run)


steps = (1, 2, 4, 8)
by_steps = np.array([accuracy(tl.word_problems(100, steps=n, seed=3)) for n in steps])
large = accuracy(tl.word_problems(100, steps=2, scale=10, seed=3))
for n, (m, r) in zip(steps, by_steps, strict=True):
    print(f"{n} steps: mental {m:.2f}, program {r:.2f}")
print(f"numbers 10 times larger: mental {large[0]:.2f}, program {large[1]:.2f}")
assert np.allclose(by_steps[:, 1], 1, rtol=1e-6)
assert by_steps[-1, 0] < by_steps[0, 0]
assert large[0] < 0.1 and np.isclose(large[1], 1, rtol=1e-6)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(steps, by_steps[:, 1], "s-", label="program + calculator")
axes[0].plot(steps, by_steps[:, 0], "o-", label="mental arithmetic")
axes[0].set_xticks(steps)
axes[0].set_ylim(0, 1.05)
axes[0].set_xlabel("steps in the problem")
axes[0].set_ylabel("fraction solved")
axes[0].legend()
plots.plot_rates(
    {"mental\narithmetic": large[0], "program +\ncalculator": large[1]},
    ylabel="fraction solved",
    ax=axes[1],
)
axes[1].set_title("Numbers ten times larger")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A model does each sum correctly with probability 0.98 and writes a correct program with
# probability 0.9. From how many steps on is the program the better choice?
#
# A worked solution is in :doc:`/exercises/tools`.
