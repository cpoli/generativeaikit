generativeaikit.evaluation
==========================

.. include:: /_generated/nav/evaluation.rst

.. automodule:: generativeaikit.evaluation
   :no-members:

Ways to score language and generative models: edit distance and word
error rate, perplexity, BLEU, ROUGE and BERTScore, the Inception Score, FID,
precision-recall curves and MAUVE, calibration and temperature scaling,
multiple-choice benchmarks, pass@k, Elo and Bradley–Terry leaderboards,
LLM-as-a-judge position bias, Min-K% contamination detection and
tinyBenchmarks item response theory. Older foundations are here too: the
Brier score, Shannon's guessing game, Cohen's kappa, and precision, recall
and the F-measure. So are checks on the scores themselves: bootstrap
significance tests, annotation artifacts and length-controlled win rates.
Pretrained networks are replaced by
stand-ins: random-projection features of Gaussian mixtures for Inception,
Shakespeare co-occurrence embeddings for BERT, character n-grams for
language models, template sentences for inference benchmarks, and simulated
voters, annotators and judges. Every name below is also
available directly from ``generativeaikit.evaluation``. Plotting helpers live in
:mod:`generativeaikit.evaluation.visualizers`, which ``import generativeaikit`` does not load.

Results
-------

.. automodule:: generativeaikit.evaluation.core.base
   :members:

Edit distance
-------------

.. automodule:: generativeaikit.evaluation.systems.edit_distance
   :members:

Perplexity of character n-grams
-------------------------------

.. automodule:: generativeaikit.evaluation.systems.perplexity
   :members:

Elo and Bradley–Terry ratings
-----------------------------

.. automodule:: generativeaikit.evaluation.systems.ratings
   :members:

BLEU and ROUGE
--------------

.. automodule:: generativeaikit.evaluation.systems.overlap
   :members:

Inception Score and FID
-----------------------

.. automodule:: generativeaikit.evaluation.systems.generative
   :members:

Calibration
-----------

.. automodule:: generativeaikit.evaluation.systems.calibration
   :members:

Precision–recall curves and MAUVE
---------------------------------

.. automodule:: generativeaikit.evaluation.systems.divergence
   :members:

BERTScore
---------

.. automodule:: generativeaikit.evaluation.systems.bertscore
   :members:

Multiple-choice scoring
-----------------------

.. automodule:: generativeaikit.evaluation.systems.multiple_choice
   :members:

pass@k
------

.. automodule:: generativeaikit.evaluation.systems.pass_at_k
   :members:

LLM-as-a-judge
--------------

.. automodule:: generativeaikit.evaluation.systems.judge
   :members:

Contamination detection
-----------------------

.. automodule:: generativeaikit.evaluation.systems.contamination
   :members:

Item response theory and tinyBenchmarks
---------------------------------------

.. automodule:: generativeaikit.evaluation.systems.irt
   :members:

The Brier score and proper scoring rules
----------------------------------------

.. automodule:: generativeaikit.evaluation.systems.scoring_rules
   :members:

Shannon's guessing game
-----------------------

.. automodule:: generativeaikit.evaluation.systems.guessing
   :members:

Agreement between annotators
----------------------------

.. automodule:: generativeaikit.evaluation.systems.agreement
   :members:

Precision, recall and the F-measure
-----------------------------------

.. automodule:: generativeaikit.evaluation.systems.fmeasure
   :members:

Bootstrap significance tests
----------------------------

.. automodule:: generativeaikit.evaluation.systems.significance
   :members:

Annotation artifacts
--------------------

.. automodule:: generativeaikit.evaluation.systems.artifacts
   :members:

Length-controlled win rates
---------------------------

.. automodule:: generativeaikit.evaluation.systems.length_control
   :members:

Utilities
---------

.. automodule:: generativeaikit.evaluation.utils.text
   :members:

.. automodule:: generativeaikit.evaluation.utils.numerics
   :members:

.. automodule:: generativeaikit.evaluation.utils.clustering
   :members:

Plots
-----

.. automodule:: generativeaikit.evaluation.visualizers
   :no-members:

.. automodule:: generativeaikit.evaluation.visualizers.plots
   :members:
