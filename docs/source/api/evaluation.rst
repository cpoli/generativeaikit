llmkit.evaluation
=================

.. include:: /_generated/nav/evaluation.rst

.. automodule:: llmkit.evaluation
   :no-members:

Ways to score language and generative models: edit distance and word
error rate, perplexity, BLEU, ROUGE and BERTScore, the Inception Score, FID,
precision-recall curves and MAUVE, calibration and temperature scaling,
multiple-choice benchmarks, pass@k, Elo and Bradley–Terry leaderboards,
LLM-as-a-judge position bias, Min-K% contamination detection and
tinyBenchmarks item response theory. Pretrained networks are replaced by
stand-ins: random-projection features of Gaussian mixtures for Inception,
Shakespeare co-occurrence embeddings for BERT, character n-grams for
language models and simulated voters and judges. Every name below is also
available directly from ``llmkit.evaluation``. Plotting helpers live in
:mod:`llmkit.evaluation.visualizers`, which ``import llmkit`` does not load.

Results
-------

.. automodule:: llmkit.evaluation.core.base
   :members:

Edit distance
-------------

.. automodule:: llmkit.evaluation.systems.edit_distance
   :members:

Perplexity of character n-grams
-------------------------------

.. automodule:: llmkit.evaluation.systems.perplexity
   :members:

Elo and Bradley–Terry ratings
-----------------------------

.. automodule:: llmkit.evaluation.systems.ratings
   :members:

BLEU and ROUGE
--------------

.. automodule:: llmkit.evaluation.systems.overlap
   :members:

Inception Score and FID
-----------------------

.. automodule:: llmkit.evaluation.systems.generative
   :members:

Calibration
-----------

.. automodule:: llmkit.evaluation.systems.calibration
   :members:

Precision–recall curves and MAUVE
---------------------------------

.. automodule:: llmkit.evaluation.systems.divergence
   :members:

BERTScore
---------

.. automodule:: llmkit.evaluation.systems.bertscore
   :members:

Multiple-choice scoring
-----------------------

.. automodule:: llmkit.evaluation.systems.multiple_choice
   :members:

pass@k
------

.. automodule:: llmkit.evaluation.systems.pass_at_k
   :members:

LLM-as-a-judge
--------------

.. automodule:: llmkit.evaluation.systems.judge
   :members:

Contamination detection
-----------------------

.. automodule:: llmkit.evaluation.systems.contamination
   :members:

Item response theory and tinyBenchmarks
---------------------------------------

.. automodule:: llmkit.evaluation.systems.irt
   :members:

Utilities
---------

.. automodule:: llmkit.evaluation.utils.text
   :members:

.. automodule:: llmkit.evaluation.utils.numerics
   :members:

.. automodule:: llmkit.evaluation.utils.clustering
   :members:

Plots
-----

.. automodule:: llmkit.evaluation.visualizers
   :no-members:

.. automodule:: llmkit.evaluation.visualizers.plots
   :members:
