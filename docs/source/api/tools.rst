llmkit.tools
============

.. include:: /_generated/nav/tools.rst

.. automodule:: llmkit.tools
   :no-members:

Every public name in ``core.base`` and ``systems`` is re-exported as
``llmkit.tools.<name>``; for example ``llmkit.tools.sparse_search`` is
:func:`llmkit.tools.systems.sparse.sparse_search`. Retrieval covers sparse and dense
search and approximate nearest neighbours; the retrieval-augmented language models run a
:class:`~llmkit.neural.TinyGPT` next to a datastore; agents act only on the simulated
tools of :mod:`llmkit.tools.systems.environments`, whose model output is parsed and never
executed. Results are frozen dataclasses in :mod:`llmkit.tools.core.base`. Plots live in
:mod:`llmkit.tools.visualizers.plots`, which ``import llmkit`` does not load. The history
behind each module is in :doc:`/history/tools_breakthroughs`.

Core types
----------

.. automodule:: llmkit.tools.core.base
   :members:

Sparse retrieval: TF-IDF, BM25 and LSA
--------------------------------------

.. automodule:: llmkit.tools.systems.sparse
   :members:

Approximate nearest neighbours: LSH, product quantization and HNSW
------------------------------------------------------------------

.. automodule:: llmkit.tools.systems.ann
   :members:

Dense retrieval: DPR and ColBERT
--------------------------------

.. automodule:: llmkit.tools.systems.dense
   :members:

Memory networks
---------------

.. automodule:: llmkit.tools.systems.memnet
   :members:

Retrieval-augmented language models: kNN-LM, RAG and RETRO
----------------------------------------------------------

.. automodule:: llmkit.tools.systems.retrieval_lm
   :members:

Position in the context
-----------------------

.. automodule:: llmkit.tools.systems.context
   :members:

Simulated tools and environments
--------------------------------

.. automodule:: llmkit.tools.systems.environments
   :members:

Agents: ReAct, Reflexion, debate and generative agents
------------------------------------------------------

.. automodule:: llmkit.tools.systems.agents
   :members:

Toolformer
----------

.. automodule:: llmkit.tools.systems.toolformer
   :members:

Helpers
-------

.. automodule:: llmkit.tools.utils
   :members:

Plots
-----

.. automodule:: llmkit.tools.visualizers.plots
   :members:
