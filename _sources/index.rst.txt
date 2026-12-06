generativeaikit: Learn How Language Models Work in NumPy
========================================================

.. include:: /_generated/vars.rst

**generativeaikit** is a teaching toolkit for language models and generative AI,
spanning |num_subpackages| subpackages -- from n-grams and tokenizers to
attention, diffusion, scaling laws, alignment, reasoning and interpretability --
under one small, typed API. Every model is written from scratch in NumPy, on a
tape-based autodiff engine whose gradients are checked against finite
differences, and small enough to train on a laptop in seconds.

Every subpackage's :doc:`history </history/index>` page traces the
breakthroughs behind it and links each one to the code and the gallery
experiment that reproduce it.

.. important::

   This is teaching software, and **everything runs offline**: no API calls, no
   downloaded weights, no network access. Tiny models reproduce mechanisms and
   qualitative curves, not fluent output. :doc:`/scope` states every boundary.

.. note::

   The package is being built. The subpackages below are empty skeletons until
   their domain sessions land; see ``ROADMAP.md``.

Install
-------

.. code-block:: bash

   pip install generativeaikit            # NumPy only
   pip install "generativeaikit[plot]"    # adds Matplotlib for the visualizers

``import generativeaikit`` loads NumPy and never Matplotlib. :doc:`/scope` states the
model boundaries, and :doc:`/contributing` covers development.

.. code-block:: python

   import generativeaikit

   text = generativeaikit.datasets.shakespeare("train")

.. toctree::
   :maxdepth: 2
   :caption: Subpackages
   :hidden:

   subpackages/index

.. toctree::
   :maxdepth: 2
   :caption: History
   :hidden:

   history/index

.. toctree::
   :maxdepth: 2
   :caption: Examples
   :hidden:

   examples/index

.. toctree::
   :maxdepth: 2
   :caption: Learn
   :hidden:

   exercises/index
   scope

.. toctree::
   :maxdepth: 2
   :caption: API
   :hidden:

   api/index

.. rubric:: Related toolkits

Sibling Python toolkits for learning and teaching, built the same way:

- `blockchainkit <https://cpoli.github.io/blockchainkit/>`__ -- cryptography and blockchains
- `chemistrykit <https://cpoli.github.io/chemistrykit/>`__ -- computational chemistry
- `cybersecuritykit <https://cpoli.github.io/cybersecuritykit/>`__ -- cybersecurity
- `engineeringkit <https://cpoli.github.io/engineeringkit/>`__ -- computational engineering
- `financialkit <https://cpoli.github.io/financialkit/>`__ -- quantitative finance
- `mathematicskit <https://cpoli.github.io/mathematicskit/>`__ -- computational mathematics
- `physicskit <https://cpoli.github.io/physicskit/>`__ -- computational physics
- `tbkit <https://cpoli.github.io/tbkit/>`__ -- tight-binding models, band topology and quantum transport
