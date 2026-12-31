Conventions
===========

What the numbers and arrays in generativeaikit mean.

Array shapes
------------

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Array
     - Shape
     - Meaning
   * - Token ids
     - ``(B, T)``
     - Integers from 0 to ``vocab - 1``; ``B`` sequences of ``T`` positions
   * - Hidden states
     - ``(B, T, d_model)``
     - One vector per position
   * - Logits
     - ``(B, T, vocab)``
     - Scores before the softmax
   * - Images for a convolution
     - ``(B, C, H, W)``
     - Channels before height and width
   * - Images from :mod:`generativeaikit.datasets`
     - ``(N, H, W)``
     - One channel, values from 0 to 1
   * - Points
     - ``(N, 2)``
     - One row per point

The logits at position ``t`` predict the token at position ``t + 1``. The batches
from :func:`~generativeaikit.datasets.batches` are already shifted, so ``y`` holds
the next token of every position of ``x``:

.. code-block:: python

   import numpy as np

   from generativeaikit import datasets, evaluation, neural as nn

   batch = next(iter(datasets.batches(np.arange(80), context=32, batch=16, seed=0)))
   print(batch.x.shape)  # (16, 32)
   print(bool((batch.y == batch.x + 1).all()))  # True

   model = nn.TinyGPT.from_config(nn.TINY_25K, seed=0)
   print(model(batch.x).shape)  # (16, 32, 84)

Loss, perplexity and bits
-------------------------

A loss is a mean negative log-likelihood in **nats** (natural logarithm). An
untrained model starts near ``log(vocab)``, a blind guess.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Quantity
     - From a loss ``L``
     - Blind guess over 84 characters
   * - Loss
     - ``L``
     - 4.43 nats
   * - Perplexity
     - ``exp(L)``
     - 84
   * - Bits per character
     - ``L / log(2)``
     - 6.39 bits

.. code-block:: python

   blind = np.log(np.full(100, 1 / 84))
   print(round(-blind.mean(), 2))  # 4.43
   print(round(evaluation.perplexity(blind), 2))  # 84.0
   print(round(evaluation.bits_per_character(blind), 2))  # 6.39

:func:`~generativeaikit.evaluation.perplexity` takes the log-probabilities of the
correct tokens, while :func:`generativeaikit.ngrams.perplexity` takes a model and
the held-out ids. Compare perplexities only between models with the same
vocabulary.

Seeds and precision
-------------------

Every function that draws random numbers takes a ``seed``, or a
``numpy.random.Generator`` named ``rng``. The same seed gives the same result on
the same machine:

.. code-block:: python

   a = datasets.digits(4, seed=0)
   b = datasets.digits(4, seed=0)
   print(np.array_equal(a.images, b.images))  # True

Arrays are ``float64`` unless a function says otherwise. Between machines, the last
digits of a trained model can still differ, because NumPy uses different linear
algebra libraries. Compare floats with a tolerance:

.. code-block:: python

   print(bool(np.isclose(0.1 + 0.2, 0.3, rtol=1e-6)))  # True

Names
-----

Each algorithm keeps the notation of the paper that introduced it, and its
docstring cites that paper. The :doc:`glossary </glossary>` explains the terms.
