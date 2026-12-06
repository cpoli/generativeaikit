"""Matplotlib figures for :mod:`generativeaikit.autoencoders`.

Not imported by the subpackage, so ``import generativeaikit`` never loads matplotlib.
"""

from .plots import (
    plot_codebook_usage,
    plot_curves,
    plot_directions,
    plot_image_grid,
    plot_latents,
    plot_quantization,
    plot_weights,
)

__all__: list[str] = [
    "plot_codebook_usage",
    "plot_curves",
    "plot_directions",
    "plot_image_grid",
    "plot_latents",
    "plot_quantization",
    "plot_weights",
]
