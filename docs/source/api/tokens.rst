llmkit.tokens
=============

.. include:: /_generated/nav/tokens.rst

.. automodule:: llmkit.tokens
   :no-members:

Every public name in ``core.base`` and ``systems`` is re-exported as
``llmkit.tokens.<name>``; for example ``llmkit.tokens.train_bpe`` is
:func:`llmkit.tokens.systems.bpe.train_bpe`. Tokenizers share the
:class:`~llmkit.tokens.core.base.Tokenizer` protocol (``encode``, ``decode`` and
``vocab_size``), and embedding methods return
:class:`~llmkit.tokens.core.base.Embeddings`. Plots live in
:mod:`llmkit.tokens.visualizers.plots`, which ``import llmkit`` does not load.
The history behind each module is in :doc:`/history/tokens_breakthroughs`.

Core types
----------

.. automodule:: llmkit.tokens.core.base
   :members:

Compression: Gage's byte pair encoding
--------------------------------------

.. automodule:: llmkit.tokens.systems.compression
   :members:

Byte pair encoding and byte-level BPE
-------------------------------------

.. automodule:: llmkit.tokens.systems.bpe
   :members:

WordPiece
---------

.. automodule:: llmkit.tokens.systems.wordpiece
   :members:

Unigram language model
----------------------

.. automodule:: llmkit.tokens.systems.unigram
   :members:

SentencePiece
-------------

.. automodule:: llmkit.tokens.systems.sentencepiece
   :members:

Bytes and ByT5
--------------

.. automodule:: llmkit.tokens.systems.bytes
   :members:

Glitch tokens
-------------

.. automodule:: llmkit.tokens.systems.glitch
   :members:

Byte n-gram entropy and BLT patches
-----------------------------------

.. automodule:: llmkit.tokens.systems.byte_ngram
   :members:

Distributional semantics and PPMI
---------------------------------

.. automodule:: llmkit.tokens.systems.distributional
   :members:

Latent semantic analysis
------------------------

.. automodule:: llmkit.tokens.systems.lsa
   :members:

Collobert and Weston
--------------------

.. automodule:: llmkit.tokens.systems.cw
   :members:

word2vec
--------

.. automodule:: llmkit.tokens.systems.word2vec
   :members:

Analogies
---------

.. automodule:: llmkit.tokens.systems.analogy
   :members:

GloVe
-----

.. automodule:: llmkit.tokens.systems.glove
   :members:

Debiasing
---------

.. automodule:: llmkit.tokens.systems.debias
   :members:

fastText
--------

.. automodule:: llmkit.tokens.systems.fasttext
   :members:

Utilities: text
---------------

.. automodule:: llmkit.tokens.utils.text
   :members:

Utilities: skip-gram with negative sampling
-------------------------------------------

.. automodule:: llmkit.tokens.utils.sgns
   :members:

Utilities: gradient checks
--------------------------

.. automodule:: llmkit.tokens.utils.gradcheck
   :members:

Visualizers
-----------

.. automodule:: llmkit.tokens.visualizers.plots
   :members:
