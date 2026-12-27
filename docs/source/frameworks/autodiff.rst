Automatic differentiation
=========================

All three systems compute reverse-mode gradients. The kit and PyTorch record a *tape*
while the forward pass runs, then walk it backwards. JAX transforms a *function* into
another function that returns its gradient.

The example is one softmax cross-entropy: four inputs, three classes.

The kit
-------

.. code-block:: pycon

   >>> import numpy as np
   >>> from generativeaikit import neural as nn
   >>> rng = np.random.default_rng(0)
   >>> x, y = rng.normal(size=(4, 5)), np.array([0, 2, 1, 2])
   >>> w0 = rng.normal(size=(5, 3))

   >>> w = nn.Tensor(w0, requires_grad=True)
   >>> loss = nn.cross_entropy(nn.Tensor(x) @ w, y)
   >>> loss.backward()
   >>> w.grad.shape
   (5, 3)

``loss.backward()`` visits the recorded operations in reverse topological order and calls
each one's vector-Jacobian product. :doc:`The neural subpackage </api/neural>`
shows that code.

PyTorch
-------

.. code-block:: pycon

   >>> import torch
   >>> wt = torch.tensor(w0, requires_grad=True)
   >>> loss_t = torch.nn.functional.cross_entropy(torch.tensor(x) @ wt, torch.tensor(y))
   >>> loss_t.backward()
   >>> np.allclose(loss.data, loss_t.item()), np.allclose(w.grad, wt.grad.numpy())
   (True, True)

The structure is the same line for line. In both, a second ``backward`` *adds* to
``grad``, which is why training loops clear it at every step.

JAX
---

JAX has no ``requires_grad`` and no ``grad`` attribute. You write the loss as a function
of its parameters, and ``jax.grad`` returns the function that computes its gradient.

.. code-block:: pycon

   >>> import jax
   >>> import jax.numpy as jnp
   >>> jax.config.update("jax_enable_x64", True)  # JAX defaults to float32
   >>> def loss_fn(w):
   ...     logp = jax.nn.log_softmax(jnp.asarray(x) @ w)
   ...     return -logp[jnp.arange(len(y)), y].mean()
   >>> grad_fn = jax.grad(loss_fn)
   >>> np.allclose(w.grad, grad_fn(jnp.asarray(w0)))
   True

Because the result is an ordinary function, transforms compose. The gradient can be
differentiated again, here into a Hessian-vector product, or compiled with ``jax.jit``:

.. code-block:: pycon

   >>> v = jnp.ones((5, 3))
   >>> hvp = jax.jvp(grad_fn, (jnp.asarray(w0),), (v,))[1]
   >>> hvp.shape
   (5, 3)
   >>> np.allclose(jax.jit(grad_fn)(w0), w.grad)
   True

The kit's tape does not record its own backward pass, so it cannot do this. PyTorch can,
with ``create_graph=True``.

What to remember
----------------

=====================  ==========================  ===========================
Kit                    PyTorch                     JAX
=====================  ==========================  ===========================
``nn.Tensor``          ``torch.Tensor``            ``jax.Array`` (immutable)
``loss.backward()``    ``loss.backward()``         ``jax.grad(loss_fn)(w)``
``w.grad``             ``w.grad``                  the returned value
``nn.no_grad()``       ``torch.no_grad()``         not needed
=====================  ==========================  ===========================
