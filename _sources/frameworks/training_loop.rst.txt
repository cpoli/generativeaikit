The training loop and Adam
==========================

Every training loop repeats four steps: compute the loss, clear the old gradients,
backpropagate, update. This page fits the same small regression network three times from
the same initial weights.

The kit
-------

.. code-block:: pycon

   >>> import numpy as np
   >>> from generativeaikit import neural as nn
   >>> rng = np.random.default_rng(0)
   >>> x = rng.uniform(-2, 2, size=(64, 1))
   >>> y = np.sin(2 * x)
   >>> net = nn.MLP([1, 16, 1], activation="tanh", rng=0)
   >>> start = {name: p.data.copy() for name, p in net.named_parameters()}
   >>> sorted((name, value.shape) for name, value in start.items())
   [('layers.0.bias', (16,)), ('layers.0.weight', (1, 16)), ('layers.1.bias', (1,)), ('layers.1.weight', (16, 1))]

   >>> opt = nn.Adam(net.parameters(), lr=0.01)
   >>> losses = []
   >>> for step in range(200):
   ...     loss = ((net(nn.Tensor(x)) - y) ** 2).mean()
   ...     opt.zero_grad()
   ...     loss.backward()
   ...     opt.step()
   ...     losses.append(float(loss.data))
   >>> losses[-1] < 0.2 * losses[0]
   True

PyTorch
-------

One convention differs. The kit stores a linear layer's weight as ``(in, out)`` and
computes ``x @ W``; PyTorch stores ``(out, in)``. Copying weights across needs a
transpose.

.. code-block:: pycon

   >>> import torch
   >>> net_t = torch.nn.Sequential(
   ...     torch.nn.Linear(1, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)
   ... ).double()
   >>> with torch.no_grad():
   ...     for i, layer in enumerate([net_t[0], net_t[2]]):
   ...         _ = layer.weight.copy_(torch.tensor(start[f"layers.{i}.weight"].T))
   ...         _ = layer.bias.copy_(torch.tensor(start[f"layers.{i}.bias"]))

   >>> opt_t = torch.optim.Adam(net_t.parameters(), lr=0.01)
   >>> xt, yt = torch.tensor(x), torch.tensor(y)
   >>> losses_t = []
   >>> for step in range(200):
   ...     loss_t = ((net_t(xt) - yt) ** 2).mean()
   ...     opt_t.zero_grad()
   ...     loss_t.backward()
   ...     opt_t.step()
   ...     losses_t.append(loss_t.item())
   >>> np.allclose(losses, losses_t)
   True

All 200 losses agree: ``torch.optim.Adam`` is the same algorithm with the same defaults.

JAX
---

JAX arrays are immutable, so nothing is updated in place. The parameters and Adam's
moments go into a pure function, and new ones come out. That lets ``jax.jit`` compile the
whole step.

.. code-block:: pycon

   >>> import jax
   >>> import jax.numpy as jnp
   >>> jax.config.update("jax_enable_x64", True)
   >>> def loss_fn(p):
   ...     h = jnp.tanh(x @ p["layers.0.weight"] + p["layers.0.bias"])
   ...     return ((h @ p["layers.1.weight"] + p["layers.1.bias"] - y) ** 2).mean()

   >>> @jax.jit
   ... def adam_step(p, m, v, n, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
   ...     loss, g = jax.value_and_grad(loss_fn)(p)
   ...     m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
   ...     v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)
   ...     def update(p, m, v):
   ...         return p - lr * (m / (1 - b1**n)) / (jnp.sqrt(v / (1 - b2**n)) + eps)
   ...     return jax.tree.map(update, p, m, v), m, v, loss

   >>> p = {name: jnp.asarray(value) for name, value in start.items()}
   >>> m = v = jax.tree.map(jnp.zeros_like, p)
   >>> losses_j = []
   >>> for n in range(1, 201):
   ...     p, m, v, loss_j = adam_step(p, m, v, n)
   ...     losses_j.append(float(loss_j))
   >>> np.allclose(losses, losses_j)
   True

``jax.tree.map`` applies a function to every array in the nested parameter dictionary.
There is no ``zero_grad``, since each call returns fresh gradients. In practice you would
take the optimizer from a library such as Optax, which has the same shape: state in, state
out.
