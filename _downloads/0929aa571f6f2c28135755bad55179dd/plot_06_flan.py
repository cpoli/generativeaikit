r"""
Finetuned language models are zero-shot learners (2021)
=======================================================

Wei et al. (FLAN) fine-tuned a pretrained model on many tasks, each phrased as a
natural-language *instruction*, and found that it followed new instructions far better.
The instruction is what lets one set of weights hold many input-output maps:

.. math::

   p_\theta(y \mid \text{instruction}, x) \quad\text{instead of}\quad p_\theta(y \mid x).

Here three sequence tasks, copy, reverse and sort, share their inputs. One model sees
an instruction token naming the task; the other sees the same uninformative ``"?"``
in every row and can only guess which map is wanted.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit import neural as nn
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment

# %%
# Instructed and uninstructed training
# ------------------------------------
# The same 3000 rows and the same model; only the first token differs.

results = {}
for instructed in (True, False):
    train = al.instruction_tasks(3000, instructed=instructed, seed=0)
    test = al.instruction_tasks(300, instructed=instructed, seed=9)
    model = nn.TinyGPT.from_config(al.instruction_config(train), seed=0)
    al.pretrain(model, al.instruction_data(train), steps=600, batch=64, seed=0)
    name = "with instructions" if instructed else 'with "?"'
    results[name] = al.task_accuracy(model, test)
    print(
        f"{name:>17}: "
        + ", ".join(f"{t} {a:.2f}" for t, a in zip(train.tasks, results[name], strict=True))
    )
print(f"{model.num_parameters():,} parameters")
assert results["with instructions"].mean() > results['with "?"'].mean() + 0.2

fig, ax = plt.subplots(figsize=(6, 3.8))
plots.plot_task_accuracy(results, train.tasks, ax)
ax.set_title("one model, three tasks")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# FLAN's headline was zero-shot transfer to held-out task *clusters*. Train on
# ``tasks=("copy", "reverse")`` only, then measure ``task_accuracy`` with a test set
# whose rows ask to sort: why can an instruction token never transfer here?
#
# A worked solution is in :doc:`/exercises/alignment`.
