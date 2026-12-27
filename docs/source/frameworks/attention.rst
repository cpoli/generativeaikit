Causal self-attention
=====================

:class:`~generativeaikit.neural.CausalSelfAttention` projects each position to a query,
a key and a value, and lets position :math:`t` average the values at positions up to
:math:`t`. PyTorch provides the averaging as one fused function,
``scaled_dot_product_attention``.

The kit
-------

.. code-block:: pycon

   >>> import numpy as np
   >>> from generativeaikit import neural as nn
   >>> x = np.random.default_rng(0).normal(size=(2, 6, 32))  # batch, time, width
   >>> attn = nn.CausalSelfAttention(32, 4, rng=0)
   >>> out = attn(nn.Tensor(x)).data
   >>> out.shape
   (2, 6, 32)

PyTorch
-------

The module holds the same two linear layers. Splitting into heads and the causal mask are
the only other steps.

.. code-block:: pycon

   >>> import torch
   >>> import torch.nn.functional as F
   >>> class CausalSelfAttention(torch.nn.Module):
   ...     def __init__(self, d_model, n_heads):
   ...         super().__init__()
   ...         self.n_heads = n_heads
   ...         self.qkv = torch.nn.Linear(d_model, 3 * d_model)
   ...         self.proj = torch.nn.Linear(d_model, d_model)
   ...
   ...     def forward(self, x):
   ...         B, T, D = x.shape
   ...         qkv = self.qkv(x).view(B, T, 3, self.n_heads, D // self.n_heads)
   ...         q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each (B, heads, T, head_dim)
   ...         y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
   ...         return self.proj(y.transpose(1, 2).reshape(B, T, D))

With the kit's weights copied in (transposed, see :doc:`training_loop`), the outputs
match:

.. code-block:: pycon

   >>> attn_t = CausalSelfAttention(32, 4).double()
   >>> with torch.no_grad():
   ...     for name in ("qkv", "proj"):
   ...         ours, theirs = getattr(attn, name), getattr(attn_t, name)
   ...         _ = theirs.weight.copy_(torch.tensor(ours.weight.data.T))
   ...         _ = theirs.bias.copy_(torch.tensor(ours.bias.data))
   >>> np.allclose(out, attn_t(torch.tensor(x)).detach().numpy())
   True

What the fused call hides
-------------------------

Written out, it is three lines:

.. code-block:: pycon

   >>> def attention(q, k, v):
   ...     T = q.shape[-2]
   ...     scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5
   ...     blocked = torch.ones(T, T, dtype=torch.bool).triu(1)
   ...     return scores.masked_fill(blocked, float("-inf")).softmax(-1) @ v
   >>> q, k, v = torch.randn(3, 2, 4, 6, 8, dtype=torch.float64)
   >>> torch.allclose(attention(q, k, v), F.scaled_dot_product_attention(q, k, v, is_causal=True))
   True

The fused version gives the same result, but on a GPU it can run a kernel such as
FlashAttention that never stores the :math:`T \times T` score matrix. It also never
returns the attention weights, so use the written-out form when you want to look at them.

.. warning::

   Mask conventions are opposite. In the kit, ``True`` in a boolean mask *blocks* a
   position. In ``scaled_dot_product_attention``, ``True`` means the position *takes
   part*.
