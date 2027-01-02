generativeaikit.tokens
======================

.. include:: /_generated/nav/tokens.rst

.. automodule:: generativeaikit.tokens
   :no-members:

Every public name in ``core.base`` and ``systems`` is re-exported as
``generativeaikit.tokens.<name>``; for example ``generativeaikit.tokens.train_bpe`` is
:func:`generativeaikit.tokens.systems.bpe.train_bpe`. Tokenizers share the
:class:`~generativeaikit.tokens.core.base.Tokenizer` protocol (``encode``, ``decode`` and
``vocab_size``), and embedding methods return
:class:`~generativeaikit.tokens.core.base.Embeddings`. Plots live in
:mod:`generativeaikit.tokens.visualizers.plots`, which ``import generativeaikit`` does not load.
The history behind each module is in :doc:`/history/tokens_breakthroughs`.

Core types
----------

.. automodule:: generativeaikit.tokens.core.base
   :members:

Compression: Gage's byte pair encoding
--------------------------------------

.. automodule:: generativeaikit.tokens.systems.compression
   :members:

Byte pair encoding and byte-level BPE
-------------------------------------

.. automodule:: generativeaikit.tokens.systems.bpe
   :members:

WordPiece
---------

.. automodule:: generativeaikit.tokens.systems.wordpiece
   :members:

Unigram language model
----------------------

.. automodule:: generativeaikit.tokens.systems.unigram
   :members:

SentencePiece
-------------

.. automodule:: generativeaikit.tokens.systems.sentencepiece
   :members:

Bytes and ByT5
--------------

.. automodule:: generativeaikit.tokens.systems.bytes
   :members:

Glitch tokens
-------------

.. automodule:: generativeaikit.tokens.systems.glitch
   :members:

Byte n-gram entropy and BLT patches
-----------------------------------

.. automodule:: generativeaikit.tokens.systems.byte_ngram
   :members:

Distributional semantics and PPMI
---------------------------------

.. automodule:: generativeaikit.tokens.systems.distributional
   :members:

Latent semantic analysis
------------------------

.. automodule:: generativeaikit.tokens.systems.lsa
   :members:

Collobert and Weston
--------------------

.. automodule:: generativeaikit.tokens.systems.cw
   :members:

word2vec
--------

.. automodule:: generativeaikit.tokens.systems.word2vec
   :members:

Analogies
---------

.. automodule:: generativeaikit.tokens.systems.analogy
   :members:

GloVe
-----

.. automodule:: generativeaikit.tokens.systems.glove
   :members:

Debiasing
---------

.. automodule:: generativeaikit.tokens.systems.debias
   :members:

fastText
--------

.. automodule:: generativeaikit.tokens.systems.fasttext
   :members:

Hierarchical softmax and noise-contrastive estimation
-----------------------------------------------------

.. automodule:: generativeaikit.tokens.systems.output_layers
   :members:

Word2vec as matrix factorization
--------------------------------

.. automodule:: generativeaikit.tokens.systems.factorization
   :members:

Translation between embedding spaces
------------------------------------

.. automodule:: generativeaikit.tokens.systems.translation
   :members:

Paragraph and sentence vectors
------------------------------

.. automodule:: generativeaikit.tokens.systems.sentences
   :members:

Weight tying
------------

.. automodule:: generativeaikit.tokens.systems.tying
   :members:

Contextual word vectors
-----------------------

.. automodule:: generativeaikit.tokens.systems.contextual
   :members:

The cost of tokenization
------------------------

.. automodule:: generativeaikit.tokens.systems.cost
   :members:

Utilities: text
---------------

.. automodule:: generativeaikit.tokens.utils.text
   :members:

Utilities: skip-gram with negative sampling
-------------------------------------------

.. automodule:: generativeaikit.tokens.utils.sgns
   :members:

Utilities: gradient checks
--------------------------

.. automodule:: generativeaikit.tokens.utils.gradcheck
   :members:

Visualizers
-----------

.. automodule:: generativeaikit.tokens.visualizers.plots
   :members:
