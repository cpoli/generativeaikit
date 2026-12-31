Installation
============

generativeaikit needs Python 3.10 or newer. It runs on a laptop CPU, and never
downloads a model or a dataset.

.. tab-set::

   .. tab-item:: pip

      .. code-block:: bash

         pip install "generativeaikit[plot]"

   .. tab-item:: From source

      .. code-block:: bash

         git clone https://github.com/cpoli/generativeaikit.git
         cd generativeaikit
         pip install -e ".[dev]"

   .. tab-item:: In the browser

      Open the `quickstart notebook in Colab
      <https://colab.research.google.com/github/cpoli/generativeaikit/blob/main/notebooks/quickstart.ipynb>`__.
      It installs the package for you.

The ``plot`` extra adds Matplotlib, which only the ``visualizers`` modules and the
gallery examples use. ``pip install generativeaikit`` needs NumPy alone.

Check the installation
----------------------

.. code-block:: python

   import numpy as np

   import generativeaikit
   from generativeaikit import evaluation

   print(generativeaikit.__version__)
   print(evaluation.perplexity(np.log(np.full(10, 0.25))))  # 4.0

A model that gives probability 1/4 to every correct token has a perplexity of 4.

Upgrade
-------

.. code-block:: bash

   pip install --upgrade generativeaikit

The `changelog <https://github.com/cpoli/generativeaikit/blob/main/CHANGELOG.md>`__
lists what changed in each release.
