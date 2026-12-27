A diffusion training step
=========================

Training a denoising diffusion model is a regression: pick a random noise level
:math:`t`, mix the data with Gaussian noise,

.. math:: x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \varepsilon ,

and train a network to recover :math:`\varepsilon`. The kit's
:func:`~generativeaikit.diffusion.ddpm_loss` does this for any network called as
``model(x_t, t / T, y)``.

The kit
-------

.. code-block:: pycon

   >>> import numpy as np
   >>> from generativeaikit import diffusion
   >>> from generativeaikit import neural as nn
   >>> class Denoiser(nn.Module):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.net = nn.MLP([3, 64, 2], activation="silu", rng=0)
   ...
   ...     def forward(self, x, t, y=None):
   ...         return self.net(nn.concat([x, nn.Tensor(t[:, None])], axis=1))

   >>> x0 = np.random.default_rng(1).normal(size=(128, 2)) * 0.1 + 2.0
   >>> schedule = diffusion.linear_schedule(100)
   >>> model = Denoiser()
   >>> loss = diffusion.ddpm_loss(model, x0, schedule, np.random.default_rng(0))
   >>> loss.backward()

PyTorch
-------

The network and the loss carry over directly:

.. code-block:: pycon

   >>> import torch
   >>> class DenoiserT(torch.nn.Module):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.net = torch.nn.Sequential(
   ...             torch.nn.Linear(3, 64), torch.nn.SiLU(), torch.nn.Linear(64, 2)
   ...         )
   ...
   ...     def forward(self, x, t):
   ...         return self.net(torch.cat([x, t[:, None]], dim=1))

   >>> def ddpm_loss(model, x0, alpha_bars, t, eps):
   ...     T = len(alpha_bars) - 1
   ...     ab = alpha_bars[t][:, None]
   ...     xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
   ...     return ((model(xt, t / T) - eps) ** 2).mean()

In your own training code, draw the noise with ``torch.randint(1, T + 1, (n,))`` and
``torch.randn_like(x0)``. NumPy and PyTorch generate different random numbers from the
same seed, so to compare the two this page draws them once, in NumPy, in the order the
kit uses:

.. code-block:: pycon

   >>> rng = np.random.default_rng(0)
   >>> t = torch.tensor(rng.integers(1, schedule.T + 1, size=len(x0)))
   >>> eps = torch.tensor(rng.standard_normal(x0.shape))

   >>> model_t = DenoiserT().double()
   >>> with torch.no_grad():
   ...     for ours, theirs in zip(model.net.layers, [model_t.net[0], model_t.net[2]]):
   ...         _ = theirs.weight.copy_(torch.tensor(ours.weight.data.T))
   ...         _ = theirs.bias.copy_(torch.tensor(ours.bias.data))

   >>> loss_t = ddpm_loss(model_t, torch.tensor(x0), torch.tensor(schedule.alpha_bars), t, eps)
   >>> loss_t.backward()
   >>> np.allclose(loss.data, loss_t.item())
   True
   >>> np.allclose(model.net.layers[0].weight.grad, model_t.net[0].weight.grad.numpy().T)
   True

An optimizer step completes the training step, exactly as in :doc:`training_loop`. For
images, only the network changes: a U-Net or a Transformer replaces the small MLP, and
the time enters through sinusoidal features rather than as one extra input.
