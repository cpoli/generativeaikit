generativeaikit.tools
=====================

.. include:: /_generated/nav/tools.rst

.. automodule:: generativeaikit.tools
   :no-members:

Every public name in ``core.base`` and ``systems`` is re-exported as
``generativeaikit.tools.<name>``; for example ``generativeaikit.tools.sparse_search`` is
:func:`generativeaikit.tools.systems.sparse.sparse_search`. Retrieval covers sparse and dense
search and approximate nearest neighbours; the retrieval-augmented language models run a
:class:`~generativeaikit.neural.TinyGPT` next to a datastore; agents act only on the simulated
tools of :mod:`generativeaikit.tools.systems.environments`, whose model output is parsed and never
executed. Results are frozen dataclasses in :mod:`generativeaikit.tools.core.base`. Plots live in
:mod:`generativeaikit.tools.visualizers.plots`, which ``import generativeaikit`` does not load. The history
behind each module is in :doc:`/history/tools_breakthroughs`.

Core types
----------

.. automodule:: generativeaikit.tools.core.base
   :members:

Sparse retrieval: TF-IDF, BM25 and LSA
--------------------------------------

.. automodule:: generativeaikit.tools.systems.sparse
   :members:

Relevance feedback: Rocchio and HyDE
------------------------------------

.. automodule:: generativeaikit.tools.systems.feedback
   :members:

Ranking by links: PageRank
--------------------------

.. automodule:: generativeaikit.tools.systems.links
   :members:

Approximate nearest neighbours: LSH, product quantization and HNSW
------------------------------------------------------------------

.. automodule:: generativeaikit.tools.systems.ann
   :members:

Dense retrieval: DPR and ColBERT
--------------------------------

.. automodule:: generativeaikit.tools.systems.dense
   :members:

Re-ranking with a cross-encoder
-------------------------------

.. automodule:: generativeaikit.tools.systems.cross_encoder
   :members:

Neural Turing machine
---------------------

.. automodule:: generativeaikit.tools.systems.ntm
   :members:

Memory networks
---------------

.. automodule:: generativeaikit.tools.systems.memnet
   :members:

Retrieval-augmented language models: kNN-LM, RAG and RETRO
----------------------------------------------------------

.. automodule:: generativeaikit.tools.systems.retrieval_lm
   :members:

REALM
-----

.. automodule:: generativeaikit.tools.systems.realm
   :members:

Position in the context
-----------------------

.. automodule:: generativeaikit.tools.systems.context
   :members:

Simulated tools and environments
--------------------------------

.. automodule:: generativeaikit.tools.systems.environments
   :members:

Agents: ReAct, Reflexion, debate and generative agents
------------------------------------------------------

.. automodule:: generativeaikit.tools.systems.agents
   :members:

Toolformer
----------

.. automodule:: generativeaikit.tools.systems.toolformer
   :members:

Program-aided language models
-----------------------------

.. automodule:: generativeaikit.tools.systems.pal
   :members:

Prompt injection
----------------

.. automodule:: generativeaikit.tools.systems.injection
   :members:

Helpers
-------

.. automodule:: generativeaikit.tools.utils
   :members:

Plots
-----

.. automodule:: generativeaikit.tools.visualizers.plots
   :members:
