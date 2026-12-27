From NumPy to PyTorch and JAX
=============================

The kit writes every mechanism out in NumPy so that you can read it. Real models are
trained with a framework that does the same work on a GPU. These pages put the two side
by side: the kit's code, the framework's equivalent, and a comparison showing that both
give the same numbers.

.. list-table::
   :header-rows: 1
   :widths: 44 28 28

   * - Page
     - PyTorch
     - JAX
   * - :doc:`autodiff`
     - a tape, as in the kit
     - a function transform
   * - :doc:`training_loop`
     - ``torch.optim.Adam``
     - a pure update function
   * - :doc:`attention`
     - ``scaled_dot_product_attention``
     -
   * - :doc:`gpt_block`
     - ``nn.Module``
     -
   * - :doc:`diffusion_step`
     - ``nn.Module`` and autograd
     -
   * - :doc:`per_example_gradients`
     -
     - ``vmap`` of ``grad``

PyTorch is the default because it is what you are most likely to meet. JAX appears where
its functional style shows something different.

Neither framework is a dependency of the kit. To run these pages, install them yourself
(``pip install torch jax``) next to ``generativeaikit``.

.. toctree::
   :hidden:
   :maxdepth: 1

   autodiff
   training_loop
   attention
   gpt_block
   diffusion_step
   per_example_gradients
