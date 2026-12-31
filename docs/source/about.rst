About
=====

.. include:: /_generated/vars.rst

Cite
----

.. parsed-literal::

   @software{generativeaikit,
     author  = {Poli, Charles},
     title   = {generativeaikit},
     version = {|cite_version|},
     year    = {|cite_year|},
     doi     = {|cite_doi|}
   }

Each release has its own DOI on Zenodo. Cite the one for the version you used.

How results are checked
-----------------------

- Every gallery example asserts its main numerical result before it draws a figure.
- The tests cover every line and branch of the package.
- The Python code on these pages runs in the tests or in the documentation build.
- The PyTorch and JAX pages run in their own CI job, which compares the frameworks
  with this package.

Models here are small, and the data are bundled or simulated. An example shows the
mechanism of a paper at that scale, not the paper's own benchmark numbers.

What changed
------------

The `changelog <https://github.com/cpoli/generativeaikit/blob/main/CHANGELOG.md>`__
lists the changes of each release.

Get help or contribute
----------------------

Report a problem or ask a question in the `issues
<https://github.com/cpoli/generativeaikit/issues>`__. To change the code or the
documentation, read :doc:`contributing`.

License
-------

MIT.

.. toctree::
   :hidden:

   contributing
