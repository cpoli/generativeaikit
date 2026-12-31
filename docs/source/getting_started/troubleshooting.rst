Troubleshooting
===============

Error messages
--------------

``ModuleNotFoundError: No module named 'matplotlib'``
   A ``visualizers`` module or a gallery example needs Matplotlib:
   ``pip install "generativeaikit[plot]"``.

``999 positions exceed the context 32``
   The sequence is longer than the model was built for. Pass the last ``context``
   ids, ``ids[:, -32:]``, or build the model with a larger ``context``.

``ids must be in [0, 84)``
   The ids come from a tokenizer with more entries than the model's ``vocab``. Build
   the model with ``vocab`` equal to the size of the tokenizer.

``character 'z' is not in the vocabulary``
   :class:`~generativeaikit.datasets.CharTokenizer` knows only the characters of the
   text it was built from. Build it from the training and validation text together.

``ids must be longer than context``
   The text has too few tokens for one window. Use more text or a smaller
   ``context``.

``seed must be an integer, not float``
   Counts, sizes and seeds must be integers: write ``1000``, not ``1e3``.

``split must be 'train' or 'val', not 'test'``
   The bundled Shakespeare text has only these two parts.

``backward() needs a tensor with requires_grad=True``
   Nothing in the calculation was marked for differentiation. Call ``backward()`` on
   the loss of a model, or create the input with ``requires_grad=True``.

Results that look wrong
-----------------------

**The loss stays near its first value.** A loss near ``log(vocab)`` is a blind
guess. Try a learning rate three times larger or smaller, and check that the
optimizer received ``model.parameters()``.

**The loss jumps or becomes** ``nan``. Lower the learning rate, or limit the
gradient with ``nn.train(..., clip=1.0)``.

**The training loss falls but the text is poor.** Measure the loss on
``datasets.shakespeare("val")``. If it rises while the training loss falls, the
model is memorizing.

**My numbers differ slightly from the page.** The last digits depend on the
machine. See :doc:`conventions`.

A run is slow
-------------

- Start with ``nn.TINY_25K`` and a few hundred steps, then scale up.
- The cost of attention grows with the square of ``context``.
- These models are written to be read, so each step stays visible in NumPy. For
  large models use a GPU framework: :doc:`/frameworks/index` shows the same code in
  PyTorch and JAX.

No figure appears
-----------------

In a script, call ``matplotlib.pyplot.show()`` at the end, or save the figure with
``fig.savefig("figure.png")``. Notebooks show it by themselves.

Ask for help
------------

Open an `issue <https://github.com/cpoli/generativeaikit/issues>`__ with the
shortest code that shows the problem, the full error message, and the output of
``python -c "import generativeaikit, numpy; print(generativeaikit.__version__, numpy.__version__)"``.
