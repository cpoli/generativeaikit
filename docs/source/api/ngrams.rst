llmkit.ngrams
=============

.. include:: /_generated/nav/ngrams.rst

.. automodule:: llmkit.ngrams
   :no-members:

Count-based language models and their descendants: n-gram counting,
smoothing from add-one to modified Kneser-Ney, perplexity, Shannon's entropy
bounds, class models, collocations, the hierarchical Pitman-Yor model,
Bengio's neural model with hand-written gradients, and suffix arrays with
unbounded-n counts. Every name below is also available directly from
``llmkit.ngrams``. Plotting helpers live in :mod:`llmkit.ngrams.visualizers`,
which ``import llmkit`` does not load.

Results and models
------------------

.. automodule:: llmkit.ngrams.core.base
   :members:

Counting
--------

.. automodule:: llmkit.ngrams.systems.counts
   :members:

Markov chains and sampling
--------------------------

.. automodule:: llmkit.ngrams.systems.markov
   :members:

Zipf's law
----------

.. automodule:: llmkit.ngrams.systems.zipf
   :members:

Entropy
-------

.. automodule:: llmkit.ngrams.systems.entropy
   :members:

Perplexity
----------

.. automodule:: llmkit.ngrams.systems.perplexity
   :members:

Smoothing
---------

.. automodule:: llmkit.ngrams.systems.smoothing
   :members:

Collocations
------------

.. automodule:: llmkit.ngrams.systems.collocations
   :members:

Brown clustering
----------------

.. automodule:: llmkit.ngrams.systems.brown
   :members:

Neural probabilistic language model
-----------------------------------

.. automodule:: llmkit.ngrams.systems.nplm
   :members:

Hierarchical Pitman-Yor
-----------------------

.. automodule:: llmkit.ngrams.systems.pitman_yor
   :members:

Suffix arrays and infini-gram
-----------------------------

.. automodule:: llmkit.ngrams.systems.suffix_array
   :members:

Text utilities
--------------

.. automodule:: llmkit.ngrams.utils.text
   :members:

.. automodule:: llmkit.ngrams.utils.gradcheck
   :members:

Plots
-----

.. automodule:: llmkit.ngrams.visualizers
   :no-members:

.. automodule:: llmkit.ngrams.visualizers.plots
   :members:
