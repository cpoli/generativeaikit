Per-example gradients with ``vmap``
===================================

``backward`` returns the gradient of the *mean* loss, which hides how much each example
contributed. Some methods need the individual gradients. Differentially private training
(Abadi et al. 2016) clips each one before averaging, and the spread between them measures
the gradient noise.

The kit
-------

A tape gives one gradient per backward pass, so the direct way is a loop over examples:

.. code-block:: pycon

   >>> import numpy as np
   >>> from generativeaikit import neural as nn
   >>> rng = np.random.default_rng(0)
   >>> x, y = rng.normal(size=(32, 5)), rng.integers(0, 3, size=32)
   >>> w0 = rng.normal(size=(5, 3))
   >>> def grad(x, y):
   ...     w = nn.Tensor(w0, requires_grad=True)
   ...     nn.cross_entropy(nn.Tensor(x) @ w, y).backward()
   ...     return w.grad
   >>> per_example = np.stack([grad(x[i : i + 1], y[i : i + 1]) for i in range(32)])
   >>> per_example.shape
   (32, 5, 3)
   >>> np.allclose(per_example.mean(axis=0), grad(x, y))
   True

JAX
---

Write the loss for *one* example, with no batch axis. ``jax.grad`` makes its gradient
function, and ``jax.vmap`` turns that into a function of a whole batch:

.. code-block:: pycon

   >>> import jax
   >>> import jax.numpy as jnp
   >>> jax.config.update("jax_enable_x64", True)
   >>> def loss_one(w, x, y):
   ...     return -jax.nn.log_softmax(x @ w)[y]
   >>> per_example_grad = jax.jit(jax.vmap(jax.grad(loss_one), in_axes=(None, 0, 0)))
   >>> g = per_example_grad(w0, x, y)
   >>> g.shape
   (32, 5, 3)
   >>> np.allclose(per_example, g)
   True

``in_axes=(None, 0, 0)`` says to share ``w`` and to map over the first axis of ``x`` and
``y``. No Python loop runs: ``vmap`` rewrites each operation into its batched form.

Clipping each example's gradient to norm 1 is the same idea once more, a function for one
example mapped over the batch:

.. code-block:: pycon

   >>> def clip(g, max_norm=1.0):
   ...     return g * jnp.minimum(1.0, max_norm / jnp.linalg.norm(g))
   >>> clipped = jax.vmap(clip)(g)
   >>> bool((jnp.linalg.norm(clipped, axis=(1, 2)) <= 1 + 1e-12).all())
   True

Private training then adds Gaussian noise to the sum of the clipped gradients. PyTorch
offers the same transforms as ``torch.func.grad`` and ``torch.func.vmap``.

References
----------

M. Abadi et al., "Deep learning with differential privacy", *CCS*, 2016.
