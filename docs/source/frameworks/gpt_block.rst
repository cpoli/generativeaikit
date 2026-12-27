A tiny GPT block
================

:class:`~generativeaikit.neural.TransformerBlock` is the pre-norm GPT-2 block:
``x + attn(ln1(x))``, then ``x + mlp(ln2(x))``. This page rebuilds it in PyTorch, loads
the kit's weights, and stacks it into a complete :class:`~generativeaikit.neural.TinyGPT`.

The kit
-------

.. code-block:: pycon

   >>> import numpy as np
   >>> from generativeaikit import neural as nn
   >>> gpt = nn.TinyGPT.from_config(nn.TINY_25K, seed=0)
   >>> ids = np.random.default_rng(0).integers(0, 84, size=(2, 32))
   >>> logits = gpt(ids).data
   >>> logits.shape
   (2, 32, 84)

PyTorch
-------

.. code-block:: pycon

   >>> import torch
   >>> import torch.nn.functional as F
   >>> class Block(torch.nn.Module):
   ...     def __init__(self, d_model, n_heads):
   ...         super().__init__()
   ...         self.n_heads = n_heads
   ...         self.ln1 = torch.nn.LayerNorm(d_model)
   ...         self.qkv = torch.nn.Linear(d_model, 3 * d_model)
   ...         self.proj = torch.nn.Linear(d_model, d_model)
   ...         self.ln2 = torch.nn.LayerNorm(d_model)
   ...         self.up = torch.nn.Linear(d_model, 4 * d_model)
   ...         self.down = torch.nn.Linear(4 * d_model, d_model)
   ...
   ...     def attn(self, x):
   ...         B, T, D = x.shape
   ...         qkv = self.qkv(x).view(B, T, 3, self.n_heads, D // self.n_heads)
   ...         q, k, v = qkv.permute(2, 0, 3, 1, 4)
   ...         y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
   ...         return self.proj(y.transpose(1, 2).reshape(B, T, D))
   ...
   ...     def forward(self, x):
   ...         x = x + self.attn(self.ln1(x))
   ...         return x + self.down(F.gelu(self.up(self.ln2(x)), approximate="tanh"))

   >>> class GPT(torch.nn.Module):
   ...     def __init__(self, vocab, d_model, n_layers, n_heads, context):
   ...         super().__init__()
   ...         self.tok = torch.nn.Embedding(vocab, d_model)
   ...         self.pos = torch.nn.Embedding(context, d_model)
   ...         self.blocks = torch.nn.ModuleList(Block(d_model, n_heads) for _ in range(n_layers))
   ...         self.ln_f = torch.nn.LayerNorm(d_model)
   ...
   ...     def forward(self, ids):
   ...         x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
   ...         for block in self.blocks:
   ...             x = block(x)
   ...         return self.ln_f(x) @ self.tok.weight.T  # the tied output head

Two defaults matter here. GPT-2 and the kit use the ``tanh`` approximation of GELU, while
``F.gelu`` computes the exact function unless told otherwise. Both layer norms use
``eps=1e-5``.

Loading the kit's weights
-------------------------

Only names and the transpose of linear weights differ:

.. code-block:: pycon

   >>> renames = [("gain", "weight"), ("attn.qkv", "qkv"), ("attn.proj", "proj"),
   ...            ("mlp.layers.0", "up"), ("mlp.layers.1", "down")]
   >>> state = {}
   >>> for name, p in gpt.named_parameters():
   ...     is_linear = "attn" in name or "mlp" in name
   ...     value = p.data.T if is_linear and p.ndim == 2 else p.data
   ...     for old, new in renames:
   ...         name = name.replace(old, new)
   ...     state[name] = torch.tensor(value)

   >>> c = nn.TINY_25K
   >>> gpt_t = GPT(c.vocab, c.d_model, c.n_layers, c.n_heads, c.context).double()
   >>> gpt_t.load_state_dict(state)
   <All keys matched successfully>
   >>> np.allclose(logits, gpt_t(torch.tensor(ids)).detach().numpy())
   True

The gradients agree as well:

.. code-block:: pycon

   >>> inputs, targets = ids[:, :-1], ids[:, 1:]
   >>> gpt.loss(inputs, targets).backward()
   >>> logits_t = gpt_t(torch.tensor(inputs))
   >>> F.cross_entropy(logits_t.reshape(-1, 84), torch.tensor(targets).reshape(-1)).backward()
   >>> np.allclose(gpt.tok.weight.grad, gpt_t.tok.weight.grad.numpy())
   True

From here, a larger model is mostly configuration: more layers, a wider ``d_model``,
``float32`` or lower precision, and ``.to("cuda")`` on the model and its inputs.
