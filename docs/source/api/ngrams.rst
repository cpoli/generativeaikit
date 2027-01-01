generativeaikit.ngrams
======================

.. include:: /_generated/nav/ngrams.rst

.. automodule:: generativeaikit.ngrams
   :no-members:

Count-based language models and their descendants: n-gram counting,
smoothing from add-one to modified Kneser-Ney, perplexity, Shannon's entropy
bounds, PPM compression, noisy-channel decoding, cache and maximum-entropy
models, class models, collocations, the hierarchical Pitman-Yor model,
Bengio's neural model with hand-written gradients, and suffix arrays with
unbounded-n counts. Every name below is also available directly from
``generativeaikit.ngrams``. Plotting helpers live in :mod:`generativeaikit.ngrams.visualizers`,
which ``import generativeaikit`` does not load.

Results and models
------------------

.. automodule:: generativeaikit.ngrams.core.base
   :members:

Counting
--------

.. automodule:: generativeaikit.ngrams.systems.counts
   :members:

Markov chains and sampling
--------------------------

.. automodule:: generativeaikit.ngrams.systems.markov
   :members:

Zipf's law
----------

.. automodule:: generativeaikit.ngrams.systems.zipf
   :members:

Entropy
-------

.. automodule:: generativeaikit.ngrams.systems.entropy
   :members:

Perplexity
----------

.. automodule:: generativeaikit.ngrams.systems.perplexity
   :members:

Smoothing
---------

.. automodule:: generativeaikit.ngrams.systems.smoothing
   :members:

Compression with PPM
--------------------

.. automodule:: generativeaikit.ngrams.systems.ppm
   :members:

Noisy-channel decoding
----------------------

.. automodule:: generativeaikit.ngrams.systems.noisy_channel
   :members:

Cache model
-----------

.. automodule:: generativeaikit.ngrams.systems.cache
   :members:

Maximum-entropy model
---------------------

.. automodule:: generativeaikit.ngrams.systems.maxent
   :members:

Collocations
------------

.. automodule:: generativeaikit.ngrams.systems.collocations
   :members:

Brown clustering
----------------

.. automodule:: generativeaikit.ngrams.systems.brown
   :members:

Neural probabilistic language model
-----------------------------------

.. automodule:: generativeaikit.ngrams.systems.nplm
   :members:

Hierarchical Pitman-Yor
-----------------------

.. automodule:: generativeaikit.ngrams.systems.pitman_yor
   :members:

Suffix arrays and infini-gram
-----------------------------

.. automodule:: generativeaikit.ngrams.systems.suffix_array
   :members:

Text utilities
--------------

.. automodule:: generativeaikit.ngrams.utils.text
   :members:

.. automodule:: generativeaikit.ngrams.utils.gradcheck
   :members:

Plots
-----

.. automodule:: generativeaikit.ngrams.visualizers
   :no-members:

.. automodule:: generativeaikit.ngrams.visualizers.plots
   :members:
