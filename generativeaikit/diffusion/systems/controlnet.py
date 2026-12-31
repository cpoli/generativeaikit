"""ControlNet: add a condition to a trained, frozen network through zero-initialized layers.

References
----------
Zhang, L., Rao, A. & Agrawala, M. (2023). Adding conditional control to text-to-image diffusion
models. ICCV, 3813-3824. arXiv:2302.05543.
"""

from __future__ import annotations

import copy

from generativeaikit import neural as nn
from generativeaikit.diffusion.core.base import FloatArray, IntArray
from generativeaikit.diffusion.systems.networks import ScoreMLP, _zeros

__all__ = ["ControlNet"]


class ControlNet(nn.Module):
    """A frozen :class:`~generativeaikit.diffusion.ScoreMLP` steered by a trainable copy.

    The copy starts from the base's weights and reads the noised data plus the condition. Its
    hidden states are added to the base's through linear layers whose weights start at zero, so
    training starts exactly at the pretrained model.

    Only the copy and the zero layers are parameters: the base appears neither in
    ``parameters()`` nor in ``state_dict()``, and it is never updated.

    Parameters
    ----------
    base : ScoreMLP
        Trained network. It is used as it is, not copied.
    cond_dim : int
        Size of the condition vector.

    Examples
    --------
    >>> import numpy as np
    >>> base = ScoreMLP(2, 16, rng=0)
    >>> net = ControlNet(base, 3)
    >>> x, t = nn.Tensor(np.ones((4, 2))), np.full(4, 0.5)
    >>> bool((net(x, t, cond=np.ones((4, 3))).data == base(x, t).data).all())
    True
    """

    def __init__(self, base: ScoreMLP, cond_dim: int) -> None:
        super().__init__()
        self._frozen = {"base": base}  # a dict, which Module does not search for parameters
        self.copy = ScoreMLP(
            base.inp.weight.shape[0],
            base.inp.weight.shape[1],
            depth=len(base.layers),
            n_classes=base.cond.n_classes,
            out=base.out.weight.shape[1],
        )
        self.copy.load_state_dict(copy.deepcopy(base.state_dict()))
        del self.copy.out  # the zero layers replace the copy's output layer
        hidden = base.inp.weight.shape[1]
        self.zero_in = nn.Linear(cond_dim, hidden, init=_zeros)
        self.zero_out = [nn.Linear(hidden, hidden, init=_zeros) for _ in base.layers]

    @property
    def base(self) -> ScoreMLP:
        """The frozen network."""
        return self._frozen["base"]

    def forward(
        self,
        x: nn.Tensor,
        t: FloatArray,
        y: IntArray | None = None,
        cond: FloatArray | None = None,
    ) -> nn.Tensor:
        """Map ``(n, dim)`` inputs at levels ``t`` to ``(n, out)``, steered by ``cond``.

        Parameters
        ----------
        x : Tensor
            Noised vectors, shape ``(n, dim)``.
        t : ndarray
            Noise level of each example, shape ``(n,)``.
        y : ndarray, optional
            Class labels of the base network, integers, shape ``(n,)``. Default: the null label.
        cond : ndarray, optional
            Condition of each example, shape ``(n, cond_dim)``. Default: none, which gives the
            base network's output.

        Returns
        -------
        Tensor
            Network output, shape ``(n, out)``.
        """
        base = self.base
        with nn.no_grad():
            emb = base.cond(t, y)
        h = base.inp(x) + emb.data
        if cond is None:
            for layer in base.layers:
                h = h + layer(nn.silu(h))
            out: nn.Tensor = base.out(nn.silu(h))
            return out
        g = self.copy.inp(x) + self.copy.cond(t, y) + self.zero_in(nn.Tensor(cond))
        for layer, twin, zero in zip(base.layers, self.copy.layers, self.zero_out, strict=True):
            g = g + twin(nn.silu(g))
            h = h + layer(nn.silu(h)) + zero(g)
        steered: nn.Tensor = base.out(nn.silu(h))
        return steered
